package matmul

import (
	"fmt"
	"slices"
)

// AttentionGeometry is the set of sizes describing an Attention.
type AttentionGeometry struct {
	// Batch is the product of the leading batch dimensions, which include
	// the heads.
	Batch int

	Tq, Tk int // queries, and keys and values
	D      int // features
}

// NewAttentionGeometry validates the shapes of an Attention's operands: q and
// y are (Batch..., Tq, D), and k and v are (Batch..., Tk, D).
func NewAttentionGeometry(q, k, v, y []int) (AttentionGeometry, error) {
	r := len(q)
	if r < 2 || len(k) != r || !slices.Equal(k, v) || !slices.Equal(q, y) ||
		!slices.Equal(q[:r-2], k[:r-2]) || q[r-1] != k[r-1] {
		return AttentionGeometry{}, fmt.Errorf("inconsistent attention shapes: q %v, k %v, v %v, y %v", q, k, v, y)
	}
	g := AttentionGeometry{Batch: 1, Tq: q[r-2], Tk: k[r-2], D: q[r-1]}
	for _, d := range q[:r-2] {
		g.Batch *= d
	}
	if g.Tk == 0 && g.Batch*g.Tq*g.D > 0 {
		return AttentionGeometry{}, fmt.Errorf("attention needs at least one key")
	}
	return g, nil
}
