package qwen4

import (
	"math"
	"sort"
)

// QSA (Qwen Sparse Attention) chooses the keys each query of a full
// attention layer attends to, as transformers' Qwen4ExpTextQSAIndexer does.
// The keys are grouped in blocks of IndexBlock, in order. A block's index
// key is the mean of its tokens' raw index keys, normalized and rotated to
// the position of its first token. A query's score for a block is the sum
// over its IndexHeads index queries (normalized and rotated) of the
// rectified dot products, over sqrt(IndexDim). It attends to the tokens of
// the IndexBudget/IndexBlock whole blocks before it that score highest, and
// to the tokens after the last whole block, itself among them.
//
// With no more whole blocks than that, it attends to every token before it,
// as ordinary causal attention, so QSA's index is only needed for longer
// contexts. The index keys are kept on the host, and the selection is made
// there.

// qsaState is a full attention layer's index keys.
type qsaState struct {
	pending []float32 // raw keys of the tokens after the last whole block
	pooled  []float32 // the whole blocks' index keys, normalized and rotated
	tokens  int       // keys added
}

// qsaTopBlocks returns the number of blocks each query may attend to.
func (c Config) qsaTopBlocks() int { return c.IndexBudget / c.IndexBlock }

// qsaNeeded reports whether QSA's selection matters for queries up to
// position end-1: whether any sees more whole blocks than it may attend to.
func (c Config) qsaNeeded(end int) bool { return end/c.IndexBlock > c.qsaTopBlocks() }

// add appends the raw index keys of the next tokens, (n, IndexDim), and
// makes the index keys of the blocks they complete. kNorm is the keys'
// norm's weight (with 1 added).
func (s *qsaState) add(c Config, kNorm, raw []float32) {
	d, b := c.IndexDim, c.IndexBlock
	for i := 0; i < len(raw); i += d {
		s.pending = append(s.pending, raw[i:i+d]...)
		s.tokens++
		if s.tokens%b != 0 {
			continue
		}
		key := make([]float32, d)
		for t := range b {
			for j, x := range s.pending[t*d : (t+1)*d] {
				key[j] += x
			}
		}
		for j := range key {
			key[j] /= float32(b)
		}
		normalize1p(key, kNorm, c.Eps)
		ropeHost(c, key, s.tokens-b)
		s.pooled = append(s.pooled, key...)
		s.pending = s.pending[:0]
	}
}

// reset drops all the keys.
func (s *qsaState) reset() {
	s.pending, s.pooled, s.tokens = s.pending[:0], s.pooled[:0], 0
}

// allowed returns which positions the query at position p attends to, given
// its index queries (IndexHeads, IndexDim), normalized and rotated. The
// blocks it sees must have been added.
func (s *qsaState) allowed(c Config, q []float32, p int) []bool {
	ok := make([]bool, p+1)
	b, d := c.IndexBlock, c.IndexDim
	blocks := (p + 1) / b
	if blocks <= c.qsaTopBlocks() {
		for i := range ok {
			ok[i] = true
		}
		return ok
	}
	scores := make([]float64, blocks)
	for blk := range blocks {
		key := s.pooled[blk*d : (blk+1)*d]
		var sum float32
		for h := range c.IndexHeads {
			var dot float32
			for j, x := range q[h*d : (h+1)*d] {
				dot += x * key[j]
			}
			sum += max(dot, 0)
		}
		scores[blk] = float64(sum / float32(math.Sqrt(float64(d))))
	}
	order := make([]int, blocks)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return scores[order[i]] > scores[order[j]] })
	for _, blk := range order[:c.qsaTopBlocks()] {
		for t := blk * b; t < (blk+1)*b; t++ {
			ok[t] = true
		}
	}
	for t := blocks * b; t <= p; t++ {
		ok[t] = true
	}
	return ok
}

// normalize1p normalizes x to unit RMS, and multiplies it by w.
func normalize1p(x, w []float32, eps float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	r := 1 / float32(math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i := range x {
		x[i] = x[i] * r * w[i]
	}
}

// ropeHost rotates x's first RotaryDim features as the position p, as
// transformers' apply_rotary_pos_emb does: feature j with j + RotaryDim/2.
func ropeHost(c Config, x []float32, p int) {
	half := c.RotaryDim / 2
	for j := range half {
		freq := 1 / float32(math.Pow(c.Theta, float64(float32(2*j)/float32(c.RotaryDim))))
		a := float64(freq * float32(p))
		cos, sin := float32(math.Cos(a)), float32(math.Sin(a))
		x1, x2 := x[j], x[j+half]
		x[j], x[j+half] = x1*cos-x2*sin, x2*cos+x1*sin
	}
}

// indexQueries normalizes and rotates raw index queries, (n, IndexHeads,
// IndexDim), of tokens at positions from pos, in place.
func indexQueries(c Config, q, qNorm []float32, pos int) {
	d := c.IndexDim
	for i := 0; i < len(q); i += d {
		t := i / (d * c.IndexHeads)
		normalize1p(q[i:i+d], qNorm, c.Eps)
		ropeHost(c, q[i:i+d], pos+t)
	}
}
