// Package stream runs models whose weights don't all fit on the accelerator.
// They stay in a memory-mapped checkpoint on the host, and each block's are
// uploaded just before it runs.
package stream

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Weights are a diffusion model's weights. A model is made of blocks of a few
// kinds, and those of a kind have the same shapes. The model has one graph for
// each kind, whose leaves are from Leaf, and runs it once for each block, after
// LoadBlock.
//
// From the second pass through the model, when everything else has been
// allocated, as many blocks as fit are kept on the accelerator instead of
// being streamed again (if it can tell how much memory is available).
type Weights struct {
	// Extra are BF16 tensors that aren't in the checkpoint, by name (without
	// the checkpoint's prefix). It must be set before Leaf is called.
	Extra map[string]Tensor16

	acc    toolbox.Accelerator
	file   *array.MappedCheckpoint
	prefix string // before every tensor name in file

	// streamed are the block leaves' own tensors, which blocks are streamed
	// into. kept are the weights of the blocks that stay on acc, by block
	// prefix and suffix; a leaf's Y is set to them when that block runs.
	streamed map[*autograd.Value]tensor.Tensor
	kept     map[string]map[string]tensor.Tensor
	keep     bool // whether to keep more blocks: a whole pass has run with the latest graphs
}

// Tensor16 is a BF16 tensor.
type Tensor16 struct {
	Bits  []uint16
	Shape []int
}

// Open maps the checkpoint at path, a file or a directory (see
// array.MapCheckpoint), until Close.
func Open(acc toolbox.Accelerator, path string) (*Weights, error) {
	file, err := array.MapCheckpoint(path)
	if err != nil {
		return nil, err
	}
	return New(acc, file), nil
}

// New is Open for a checkpoint that's already mapped. Weights takes ownership
// of it.
func New(acc toolbox.Accelerator, file *array.MappedCheckpoint) *Weights {
	return &Weights{
		acc:      acc,
		file:     file,
		streamed: map[*autograd.Value]tensor.Tensor{},
		kept:     map[string]map[string]tensor.Tensor{},
	}
}

// Close unmaps the checkpoint. It doesn't free the leaves, which belong to the
// model's graphs. Call Reset before freeing those.
func (w *Weights) Close() { w.file.Close() }

// checkpointPrefix is put before every tensor name by some checkpoints, such
// as those saved by ComfyUI.
const checkpointPrefix = "model.diffusion_model."

// FindPrefix finds out whether the checkpoint's names are prefixed, given the
// name of a tensor that it must have, and the prefixes it may have: by
// default none, or ComfyUI's. It returns false if there's no such tensor with
// any of them.
func (w *Weights) FindPrefix(name string, prefixes ...string) bool {
	if len(prefixes) == 0 {
		prefixes = []string{"", checkpointPrefix}
	}
	for _, w.prefix = range prefixes {
		if _, ok := w.Info(name); ok {
			return true
		}
	}
	return false
}

// Alias adds a tensor named name to the checkpoint, which is src, as
// array.MappedCheckpoint.Alias. Neither name has the checkpoint's prefix (see
// FindPrefix).
func (w *Weights) Alias(name, src string) error {
	return w.file.Alias(w.prefix+name, w.prefix+src)
}

// Names returns the names of the checkpoint's tensors, without its prefix,
// sorted.
func (w *Weights) Names() []string {
	var names []string
	for name := range w.file.Tensors {
		if n, ok := strings.CutPrefix(name, w.prefix); ok {
			names = append(names, n)
		}
	}
	slices.Sort(names)
	return names
}

// Info returns the shape and type of a tensor in the checkpoint.
func (w *Weights) Info(name string) (array.SafeTensorInfo, bool) {
	info, ok := w.file.Tensors[w.prefix+name]
	return info, ok
}

// ReadAF32 reads a tensor from the checkpoint as float32.
func (w *Weights) ReadAF32(name string) (*array.AF32, error) { return w.file.ReadAF32(w.prefix + name) }

// CheckFormats returns an error if the weights are in a format that can't be
// loaded.
func (w *Weights) CheckFormats() error {
	for name, info := range w.file.Tensors {
		// Weights in these files are to be multiplied by a scale stored
		// beside them, so loading them as they are would be wrong.
		if strings.HasSuffix(name, "scaled_fp8") || strings.HasSuffix(name, ".scale_weight") || strings.HasSuffix(name, ".comfy_quant") {
			return fmt.Errorf("scaled or quantized checkpoints aren't supported (it has a tensor %s)", name)
		}
		if !strings.HasPrefix(name, w.prefix) || len(info.Shape) != 2 {
			continue
		}
		switch info.DType {
		case "BF16", "F16", "F8_E4M3", "F32":
		default:
			return fmt.Errorf("%s is %s; only BF16, F16, F8_E4M3 and F32 weights are supported", name, info.DType)
		}
	}
	return nil
}

// CheckBlocks returns an error unless the checkpoint has exactly n blocks of a
// kind, named kind.0 to kind.n-1, which can all be loaded into the same leaves.
func (w *Weights) CheckBlocks(kind string, n int) error {
	// suffixes returns the names of block i's tensors.
	suffixes := func(i int) map[string]array.SafeTensorInfo {
		out := map[string]array.SafeTensorInfo{}
		for name, info := range w.file.Tensors {
			if suffix, ok := strings.CutPrefix(name, fmt.Sprintf("%s%s.%d.", w.prefix, kind, i)); ok {
				out[suffix] = info
			}
		}
		return out
	}
	first := suffixes(0)
	if len(first) == 0 || len(suffixes(n-1)) == 0 || len(suffixes(n)) != 0 {
		return fmt.Errorf("checkpoint doesn't have exactly %d %s", n, kind)
	}
	for i := range n {
		for suffix, info := range first {
			name := fmt.Sprintf("%s.%d.%s", kind, i, suffix)
			o, ok := w.Info(name)
			if !ok {
				return fmt.Errorf("no tensor %s", name)
			}
			if !slices.Equal(o.Shape, info.Shape) || len(o.Shape) == 2 && o.DType != info.DType {
				return fmt.Errorf("%s is %s%v, but block 0's is %s%v", name, o.DType, o.Shape, info.DType, info.Shape)
			}
		}
	}
	return nil
}

// Kept returns the number of blocks that are being kept on the accelerator.
func (w *Weights) Kept() int { return len(w.kept) }

// PassDone says that a whole pass through the model has run, so all that it
// needs has been allocated, and blocks can be kept in what's left.
func (w *Weights) PassDone() { w.keep = true }

// Reset frees the blocks that were kept, and keeps no more until PassDone. It
// must be called before building new graphs, which need room, and before
// freeing the leaves.
func (w *Weights) Reset() {
	w.freeKept()
	w.keep = false
}

// Leaf returns the leaf for a checkpoint tensor: as stored (16-bit or
// 8-bit) for matrices, which are the bulk of the weights, or rounded to BF16
// if they're F32, and F32 for vectors (biases and norm scales). Its initial value is the tensor named prefix+suffix; for a
// streamed block, other blocks' values are loaded into it with LoadBlock.
func (w *Weights) Leaf(leaves map[string]*autograd.Value, prefix, suffix string) *autograd.Value {
	if v, ok := leaves[suffix]; ok {
		return v
	}
	if t, ok := w.Extra[prefix+suffix]; ok {
		v := autograd.Concrete16(tensor.BF16, t.Bits, t.Shape...)
		leaves[suffix] = v
		return v
	}
	name := w.prefix + prefix + suffix
	info, ok := w.file.Tensors[name]
	if !ok {
		panic(fmt.Sprintf("stream: checkpoint has no tensor %q", name))
	}
	var v *autograd.Value
	if len(info.Shape) == 2 && info.DType == "F8_E4M3" {
		bits, err := w.file.View8(name)
		if err != nil {
			panic(fmt.Sprintf("stream: %v", err))
		}
		v = autograd.Concrete8(bits, info.Shape...)
	} else if len(info.Shape) == 2 {
		bits, dtype, err := w.view16(name)
		if err != nil {
			panic(fmt.Sprintf("stream: %v", err))
		}
		v = autograd.Concrete16(dtype, bits, info.Shape...)
	} else {
		a, err := w.file.ReadAF32(name)
		if err != nil {
			panic(fmt.Sprintf("stream: %v", err))
		}
		v = autograd.Concrete(a)
	}
	leaves[suffix] = v
	return v
}

// view16 returns a matrix's 16-bit values: as stored, or rounded to BF16 if
// they're F32.
func (w *Weights) view16(name string) ([]uint16, tensor.DType, error) {
	if w.file.Tensors[name].DType != "F32" {
		bits, dtype, err := w.file.View16(name)
		return bits, dtypeOf(dtype), err
	}
	values, err := w.file.View32(name)
	if err != nil {
		return nil, 0, err
	}
	// Converting is limited by memory bandwidth, so it's split between
	// the CPUs.
	bits := make([]uint16, len(values))
	n := runtime.GOMAXPROCS(0)
	var wg sync.WaitGroup
	for i := range n {
		lo, hi := i*len(values)/n, (i+1)*len(values)/n
		wg.Go(func() { array.F32ToBF16(bits[lo:hi], values[lo:hi]) })
	}
	wg.Wait()
	return bits, tensor.BF16, nil
}

func dtypeOf(safetensorsDType string) tensor.DType {
	if safetensorsDType == "BF16" {
		return tensor.BF16
	}
	return tensor.F16
}

// minAvailable is how much accelerator memory to leave for other programs
// when keeping blocks.
const minAvailable = 1 << 30

// canKeep reports whether there's room to keep another block, with the given
// leaves.
func (w *Weights) canKeep(leaves map[string]*autograd.Value) bool {
	m, ok := w.acc.(interface{ AvailableMemory() (uint64, bool) })
	if !ok || !w.keep {
		return false
	}
	available, ok := m.AvailableMemory()
	size := uint64(minAvailable)
	for _, v := range leaves {
		n := uint64(tensor.Size(v.Shape))
		switch {
		case v.Init8 != nil:
			size += n
		case v.Init16Type.Is16():
			size += 2 * n
		default:
			size += 4 * n
		}
	}
	return ok && available >= size
}

// freeKept frees the blocks that were kept on the accelerator.
func (w *Weights) freeKept() {
	for v, t := range w.streamed {
		v.Y = t
	}
	for _, ts := range w.kept {
		for _, t := range ts {
			w.acc.Free(t)
		}
	}
	clear(w.kept)
}

// LoadBlock sets leaves to the block's weights, the tensors named
// prefix+suffix: it uploads them, unless they were kept on the accelerator.
func (w *Weights) LoadBlock(leaves map[string]*autograd.Value, prefix string) error {
	if ts, ok := w.kept[prefix]; ok {
		for suffix, v := range leaves {
			v.Y = ts[suffix]
		}
		return nil
	}
	for _, v := range leaves {
		v.Y = w.streamed[v]
	}
	if !w.canKeep(leaves) {
		if err := w.uploadBlock(leaves, prefix); err != nil {
			return err
		}
		for _, v := range leaves {
			w.streamed[v] = v.Y
		}
		return nil
	}
	ts, err := w.allocBlock(leaves)
	if err != nil {
		// There's less room than it seemed, so stream the rest of this pass.
		w.keep = false
		return w.uploadBlock(leaves, prefix)
	}
	for suffix, v := range leaves {
		v.Y = ts[suffix]
	}
	w.kept[prefix] = ts
	if err := w.uploadBlock(leaves, prefix); err != nil {
		w.freeKept() // the block is incomplete
		return err
	}
	return nil
}

// allocBlock allocates another set of tensors for leaves, by suffix.
func (w *Weights) allocBlock(leaves map[string]*autograd.Value) (map[string]tensor.Tensor, error) {
	ts := map[string]tensor.Tensor{}
	for suffix, v := range leaves {
		var t tensor.Tensor
		var err error
		switch dtype := v.Y.DType(); {
		case dtype == tensor.F8E4M3:
			t, err = w.acc.Alloc8(v.Shape...)
		case dtype.Is16():
			t, err = w.acc.Alloc16(dtype, v.Shape...)
		default:
			t, err = w.acc.Alloc(v.Shape...)
		}
		if err != nil {
			for _, t := range ts {
				w.acc.Free(t)
			}
			return nil, err
		}
		ts[suffix] = t
	}
	return ts, nil
}

// uploadBlock uploads the tensors named prefix+suffix, and w.Extra's,
// into leaves.
func (w *Weights) uploadBlock(leaves map[string]*autograd.Value, prefix string) error {
	for suffix, v := range leaves {
		name := w.prefix + prefix + suffix
		if t, ok := w.Extra[prefix+suffix]; ok {
			if err := v.Set16(w.acc, t.Bits); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		} else if v.Init8 != nil {
			bits, err := w.file.View8(name)
			if err != nil {
				return err
			}
			if err := v.Set8(w.acc, bits); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		} else if v.Init16Type.Is16() {
			bits, _, err := w.view16(name)
			if err != nil {
				return err
			}
			if err := v.Set16(w.acc, bits); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		} else {
			a, err := w.file.ReadAF32(name)
			if err != nil {
				return err
			}
			if err := v.Set(w.acc, a); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		}
	}
	return nil
}
