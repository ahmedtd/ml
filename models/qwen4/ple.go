package qwen4

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/array"
)

// PLE's n-gram table: each token's 2- to NGram-grams (the token and those
// before it) are hashed by HeadsPerNGram heads each, as transformers'
// Qwen4ExpTextNGramEmbedding does:
//
//	mixed = (t[0] m[0]) xor (t[1] m[1]) xor ... xor (t[n-1] m[n-1])
//	row = mixed mod size[h] + offset[h]
//
// for head h of n-grams of n tokens, t[j] being the token j before. The
// multipliers keep the products below 2^63. A token's context starts after
// the last EOS before it, and the tokens before that (or before the
// sequence) count as EOS. The rows of the heads are concatenated.
//
// The table is 160M rows (20 GB in FP8) for Qwen4-35B-A3B, so it stays in
// the memory-mapped checkpoint, in shards, and its rows are gathered on the
// host.
type pleTable struct {
	cfg                Config
	mult               []uint64 // NGram
	offsets, sizes     []uint64 // pleHeads()
	shards             [][]byte // the rows, in shards of shardRows
	shardRows, rowSize int      // rows in each shard but the last; features in a row
	dtype              string   // of the shards: F8_E4M3, BF16 or F32
	scale              float32  // multiplying each value
}

func loadPLETable(file *array.MappedCheckpoint, prefix string, cfg Config) (*pleTable, error) {
	p := &pleTable{cfg: cfg, rowSize: cfg.pleRow(), scale: 1}
	ints := func(name string, n int) ([]uint64, error) {
		info, ok := file.Tensors[name]
		if !ok || info.DType != "I64" || !slices.Equal(info.Shape, []int{n}) {
			return nil, fmt.Errorf("want %s, I64 (%d)", name, n)
		}
		b := make([]byte, 8*n)
		if err := file.ReadBytes(name, b); err != nil {
			return nil, err
		}
		out := make([]uint64, n)
		for i := range out {
			out[i] = binary.LittleEndian.Uint64(b[8*i:])
		}
		return out, nil
	}
	base := prefix + fmt.Sprintf("layers.%d.ple.ple_embedding.", cfg.PLELayer)
	var err error
	if p.mult, err = ints(base+"layer_multipliers", cfg.NGram); err != nil {
		return nil, err
	}
	if p.offsets, err = ints(base+"ngram_heads_offsets", cfg.pleHeads()); err != nil {
		return nil, err
	}
	if p.sizes, err = ints(base+"ngram_heads_vocab_sizes", cfg.pleHeads()); err != nil {
		return nil, err
	}
	for _, m := range p.mult {
		if m == 0 || m > math.MaxInt64/uint64(cfg.VocabSize) {
			return nil, fmt.Errorf("%slayer_multipliers: %d would overflow", base, m)
		}
	}
	var rows uint64
	for i := 0; ; i++ {
		name := fmt.Sprintf("%sngram_embedding.shard_%d.weight", base, i)
		info, ok := file.Tensors[name]
		if !ok {
			if i == 0 {
				return nil, fmt.Errorf("no tensor %s", name)
			}
			break
		}
		if len(info.Shape) != 2 || info.Shape[1] != p.rowSize {
			return nil, fmt.Errorf("%s has shape %v, want rows of %d", name, info.Shape, p.rowSize)
		}
		if i == 0 {
			p.shardRows, p.dtype = info.Shape[0], info.DType
		} else if info.DType != p.dtype || info.Shape[0] > p.shardRows {
			return nil, fmt.Errorf("%s is %s %v, unlike the first shard", name, info.DType, info.Shape)
		}
		var b []byte
		switch info.DType {
		case "F8_E4M3":
			b, err = file.View8(name)
		case "BF16":
			var bits []uint16
			bits, _, err = file.View16(name)
			b = u16Bytes(bits)
		case "F32":
			var v []float32
			v, err = file.View32(name)
			b = f32Bytes(v)
		default:
			err = fmt.Errorf("%s is %s; the n-gram table must be FP8, BF16 or F32", name, info.DType)
		}
		if err != nil {
			return nil, err
		}
		p.shards = append(p.shards, b)
		rows += uint64(info.Shape[0])
	}
	for h := range p.sizes {
		if p.sizes[h] == 0 || p.offsets[h]+p.sizes[h] > rows {
			return nil, fmt.Errorf("%s: n-gram head %d's rows [%d, %d) aren't in the table of %d", base, h, p.offsets[h], p.offsets[h]+p.sizes[h], rows)
		}
	}
	if s, ok := file.Tensors[base+"ngram_embedding.weight_scale"]; ok && slices.Equal(s.Shape, []int{1}) {
		a, err := file.ReadAF32(base + "ngram_embedding.weight_scale")
		if err != nil {
			return nil, err
		}
		p.scale = a.V[0]
	} else if p.dtype == "F8_E4M3" {
		return nil, fmt.Errorf("the n-gram table is FP8, but has no %sngram_embedding.weight_scale", base)
	}
	return p, nil
}

// embed returns the embeddings of tokens, (len(tokens), PLEDim), which
// follow those of history (all the context's tokens before them).
func (p *pleTable) embed(history, tokens []int) *array.AF32 {
	cfg := p.cfg
	n, heads, row := len(tokens), cfg.pleHeads(), p.rowSize
	out := array.MakeAF32(n, cfg.PLEDim)
	all := append(slices.Clone(history[max(0, len(history)-cfg.NGram):]), tokens...)
	first := len(all) - n
	ctx := make([]uint64, cfg.NGram)
	for t := range n {
		at := first + t
		ctx[0] = uint64(all[at])
		cut := false
		for s := 1; s < cfg.NGram; s++ {
			// A token s before is in the context if no EOS comes after it
			// (or is it), before this token.
			// all holds enough of history that src < 0 is before the
			// sequence.
			src := at - s
			if src < 0 || all[src] == cfg.EOS {
				cut = true
			}
			if cut {
				ctx[s] = uint64(cfg.EOS)
			} else {
				ctx[s] = uint64(all[src])
			}
		}
		for g := 2; g <= cfg.NGram; g++ {
			mixed := ctx[0] * p.mult[0]
			for j := 1; j < g; j++ {
				mixed ^= ctx[j] * p.mult[j]
			}
			for hh := range cfg.HeadsPerNGram {
				h := (g-2)*cfg.HeadsPerNGram + hh
				p.row(int(mixed%p.sizes[h]+p.offsets[h]), out.V[(t*heads+h)*row:][:row])
			}
		}
	}
	return out
}

// row decodes a row of the table into dst.
func (p *pleTable) row(r int, dst []float32) {
	shard, local := r/p.shardRows, r%p.shardRows
	n := len(dst)
	switch p.dtype {
	case "F8_E4M3":
		array.F8E4M3ToF32(dst, p.shards[shard][local*n:][:n])
	case "BF16":
		b := p.shards[shard][2*local*n:][:2*n]
		for i := range dst {
			dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
		}
	case "F32":
		b := p.shards[shard][4*local*n:][:4*n]
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
	}
	if p.scale != 1 {
		for i := range dst {
			dst[i] *= p.scale
		}
	}
}

// u16Bytes and f32Bytes view values as their bytes, without copying.
func u16Bytes(v []uint16) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 2*len(v))
}

func f32Bytes(v []float32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 4*len(v))
}
