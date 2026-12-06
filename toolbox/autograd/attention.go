package autograd

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
)

// MaskedScore is the value CausalMask adds to masked-out attention scores.
// It is a large finite negative rather than -Inf, since GPU shader
// compilers may assume there are no infinities; after softmax's max
// subtraction, exp of it is exactly 0.
const MaskedScore = -1e30

// Attention is multi-head scaled dot-product attention over projected
// queries, keys, and values:
//
//	softmax(scale * Q Kᵀ + mask) V
//
// computed separately for each of numHeads heads, each of which gets a
// contiguous D/numHeads slice of the features.
//   - q: (B, Tq, D)
//   - k, v: (B, Tk, D)
//   - mask: nil, or added to the scores (B, numHeads, Tq, Tk), so its shape
//     must be a suffix of that: (Tq, Tk) for a causal mask, (numHeads, Tq,
//     Tk) for T5's relative position bias.
//
// Result has shape (B, Tq, D), ready for the output projection.
func Attention(q, k, v *Value, numHeads int, scale float32, mask *Value) *Value {
	if len(q.Shape) != 3 || len(k.Shape) != 3 || len(v.Shape) != 3 {
		panic(fmt.Sprintf("Attention: q, k, v must be rank 3 (B, T, D), got %v, %v, %v", q.Shape, k.Shape, v.Shape))
	}
	B, Tq, D := q.Shape[0], q.Shape[1], q.Shape[2]
	Tk := k.Shape[1]
	if k.Shape[0] != B || k.Shape[2] != D || v.Shape[0] != B || v.Shape[1] != Tk || v.Shape[2] != D {
		panic(fmt.Sprintf("Attention: inconsistent shapes q %v, k %v, v %v", q.Shape, k.Shape, v.Shape))
	}
	if numHeads < 1 || D%numHeads != 0 {
		panic(fmt.Sprintf("Attention: %d features don't split into %d heads", D, numHeads))
	}
	dh := D / numHeads

	// (B, T, D) -> (B, T, H, Dh) -> (B, H, T, Dh)
	heads := func(x *Value, t int) *Value {
		return Permute(Reshape(x, B, t, numHeads, dh), 0, 2, 1, 3)
	}
	scores := MatMul(heads(q, Tq), heads(k, Tk), matmul.Params{TransB: true, Scale: scale})
	if mask != nil {
		scores = Add(scores, mask)
	}
	out := MatMul(Softmax(scores), heads(v, Tk), matmul.Params{})
	// (B, H, Tq, Dh) -> (B, Tq, H, Dh) -> (B, Tq, D)
	return Reshape(Permute(out, 0, 2, 1, 3), B, Tq, D)
}

// CausalMask returns a (t, t) Concrete mask for Attention that lets each
// position attend only to itself and earlier positions.
func CausalMask(t int) *Value {
	m := array.MakeAF32(t, t)
	for i := 0; i < t; i++ {
		for j := i + 1; j < t; j++ {
			m.V[i*t+j] = MaskedScore
		}
	}
	return Concrete(m)
}
