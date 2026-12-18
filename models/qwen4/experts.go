package qwen4

import (
	"fmt"
	"slices"
	"sync"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// The experts are far too many to keep on the accelerator (Qwen4-35B-A3B's
// are 32 GB in FP8), but each token uses only a few. So they stay in the
// memory-mapped checkpoint, and an expertCache keeps those used most
// recently on the accelerator, uploading the others as they're needed.
//
// FP8 experts, with a scale for each 128x128 block, are uploaded as
// tensor.F8B128, which holds them exactly; BF16 and F16 ones as they are.

// expertKey names an expert: layer and index.
type expertKey struct{ layer, expert int }

// expertParts are the names of an expert's matrices, after
// "layers.N.mlp.experts.E.".
var expertParts = [3]string{"gate_proj", "up_proj", "down_proj"}

// expertSlot is a place on the accelerator for an expert's matrices.
type expertSlot struct {
	w       [3]tensor.Tensor // gate, up, down
	key     expertKey
	used    bool   // whether key's expert is in it
	lastUse uint64 // the clock when it was last used
}

type expertCache struct {
	acc    toolbox.Accelerator
	file   *array.MappedCheckpoint
	prefix string // of the checkpoint's tensor names
	cfg    Config

	dtype  tensor.DType // of the matrices on the accelerator
	shapes [3][]int     // of gate, up and down

	capacity int // the most slots
	slots    []*expertSlot
	index    map[expertKey]int // slot of each expert held
	clock    uint64

	bufs [3][]byte // for packing F8B128 blocks

	// Uploads counts the experts uploaded, and Hits those found on the
	// accelerator.
	Uploads, Hits int
}

func newExpertCache(acc toolbox.Accelerator, file *array.MappedCheckpoint, prefix string, cfg Config) (*expertCache, error) {
	c := &expertCache{acc: acc, file: file, prefix: prefix, cfg: cfg, index: map[expertKey]int{}}
	c.shapes = [3][]int{{cfg.ExpertFF, cfg.Width}, {cfg.ExpertFF, cfg.Width}, {cfg.Width, cfg.ExpertFF}}
	// Every expert must be in the same format.
	for layer := range cfg.Layers() {
		for e := range cfg.Experts {
			for i, part := range expertParts {
				name := c.name(expertKey{layer, e}, part)
				info, ok := file.Tensors[name]
				if !ok {
					return nil, fmt.Errorf("no tensor %s", name)
				}
				if !slices.Equal(info.Shape, c.shapes[i]) {
					return nil, fmt.Errorf("%s has shape %v, want %v", name, info.Shape, c.shapes[i])
				}
				var dtype tensor.DType
				switch info.DType {
				case "F8_E4M3":
					dtype = tensor.F8B128
					rows, cols := c.shapes[i][0], c.shapes[i][1]
					want := []int{(rows + 127) / 128, cols / 128}
					s, ok := file.Tensors[name+"_scale_inv"]
					if cols%128 != 0 || !ok || !slices.Equal(s.Shape, want) {
						return nil, fmt.Errorf("%s is FP8, but has no scales for 128x128 blocks (%s_scale_inv %v)", name, name, want)
					}
				case "BF16":
					dtype = tensor.BF16
				case "F16":
					dtype = tensor.F16
				default:
					return nil, fmt.Errorf("%s is %s; experts must be FP8 (with block scales), BF16 or F16", name, info.DType)
				}
				if layer == 0 && e == 0 && i == 0 {
					c.dtype = dtype
				} else if dtype != c.dtype {
					return nil, fmt.Errorf("%s is %v, but the first expert is %v", name, dtype, c.dtype)
				}
			}
		}
	}
	return c, nil
}

func (c *expertCache) name(k expertKey, part string) string {
	return fmt.Sprintf("%slayers.%d.mlp.experts.%d.%s.weight", c.prefix, k.layer, k.expert, part)
}

// bytes returns the accelerator memory an expert takes.
func (c *expertCache) bytes() int64 {
	var n int64
	for _, s := range c.shapes {
		switch {
		case c.dtype.IsQuant():
			b, _ := c.dtype.QuantBytes(s)
			n += int64(b)
		default:
			n += 2 * int64(tensor.Size(s))
		}
	}
	return n
}

// setCapacity sets the most experts to keep on the accelerator, at least
// min (the most that one step uses at once).
func (c *expertCache) setCapacity(n, min int) {
	c.capacity = max(n, min)
}

// ensure makes the experts keys (which are distinct) be on the accelerator,
// and returns their matrices, in order. Other experts are evicted as needed,
// those used least recently first, but not any of keys.
func (c *expertCache) ensure(keys []expertKey) ([][3]tensor.Tensor, error) {
	if len(keys) > c.capacity {
		return nil, fmt.Errorf("qwen4: %d experts at once, but room for only %d", len(keys), c.capacity)
	}
	c.clock++
	out := make([][3]tensor.Tensor, len(keys))
	var missing []int
	for i, k := range keys {
		if s, ok := c.index[k]; ok {
			c.slots[s].lastUse = c.clock
			out[i] = c.slots[s].w
			c.Hits++
		} else {
			missing = append(missing, i)
		}
	}
	for _, i := range missing {
		s, err := c.free()
		if err != nil {
			return nil, err
		}
		slot := c.slots[s]
		if err := c.upload(keys[i], slot); err != nil {
			slot.used = false
			return nil, err
		}
		slot.key, slot.used, slot.lastUse = keys[i], true, c.clock
		c.index[keys[i]] = s
		out[i] = slot.w
		c.Uploads++
	}
	return out, nil
}

// free returns an unused slot, allocating one if there's room, or else
// evicting the expert used least recently (before this clock).
func (c *expertCache) free() (int, error) {
	if len(c.slots) < c.capacity {
		slot := &expertSlot{}
		for i, shape := range c.shapes {
			var err error
			if c.dtype.IsQuant() {
				slot.w[i], err = c.acc.AllocQuant(c.dtype, shape...)
			} else {
				slot.w[i], err = c.acc.Alloc16(c.dtype, shape...)
			}
			if err != nil {
				for _, t := range slot.w[:i] {
					c.acc.Free(t)
				}
				if len(c.slots) == 0 {
					return 0, fmt.Errorf("while allocating an expert: %w", err)
				}
				// There's less room than we thought: make do.
				c.capacity = len(c.slots)
				return c.free()
			}
		}
		c.slots = append(c.slots, slot)
		return len(c.slots) - 1, nil
	}
	best := -1
	for s, slot := range c.slots {
		if !slot.used {
			return s, nil
		}
		if slot.lastUse < c.clock && (best < 0 || slot.lastUse < c.slots[best].lastUse) {
			best = s
		}
	}
	if best < 0 {
		return 0, fmt.Errorf("qwen4: no expert can be evicted")
	}
	delete(c.index, c.slots[best].key)
	c.slots[best].used = false
	return best, nil
}

// upload copies an expert's matrices from the checkpoint into slot. FP8
// matrices are packed into F8B128 blocks in parallel; the accelerator is
// only used from this goroutine.
func (c *expertCache) upload(k expertKey, slot *expertSlot) error {
	if c.dtype != tensor.F8B128 {
		for i, part := range expertParts {
			bits, _, err := c.file.View16(c.name(k, part))
			if err == nil {
				err = c.acc.Upload16(slot.w[i], bits)
			}
			if err != nil {
				return fmt.Errorf("%s: %w", c.name(k, part), err)
			}
		}
		return nil
	}
	errs := make([]error, 3)
	var wg sync.WaitGroup
	for i, part := range expertParts {
		wg.Go(func() {
			name := c.name(k, part)
			w, err := c.file.View8(name)
			if err != nil {
				errs[i] = err
				return
			}
			scales, err := c.file.ReadAF32(name + "_scale_inv")
			if err != nil {
				errs[i] = err
				return
			}
			n, _ := tensor.F8B128.QuantBytes(c.shapes[i])
			if len(c.bufs[i]) != n {
				c.bufs[i] = make([]byte, n)
			}
			array.PackF8B128(c.bufs[i], w, scales.V, c.shapes[i][0], c.shapes[i][1], 128)
		})
	}
	wg.Wait()
	for i, part := range expertParts {
		if errs[i] == nil {
			errs[i] = c.acc.UploadQuant(slot.w[i], c.bufs[i])
		}
		if errs[i] != nil {
			return fmt.Errorf("%s: %w", c.name(k, part), errs[i])
		}
	}
	return nil
}

// reset forgets every expert, freeing the accelerator's memory.
func (c *expertCache) reset() {
	for _, s := range c.slots {
		for _, t := range s.w {
			c.acc.Free(t)
		}
	}
	c.slots = nil
	clear(c.index)
}
