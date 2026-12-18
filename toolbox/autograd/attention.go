package autograd

import (
	"fmt"
	"slices"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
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

// HeadAttention is unmasked scaled dot-product attention on queries, keys,
// and values already split into heads:
//
//		softmax(scale * Q Kᵀ) V
//	  - q: (B, H, Tq, Dh)
//	  - k, v: (B, H, Tk, Dh)
//
// Result has shape (B, H, Tq, Dh).
//
// The queries are processed in chunks of at most chunk rows (all of them if
// chunk is 0), so that the scores of one chunk, (B, H, chunk, Tk), are all
// that exist at once when the graph is run with Infer.  Flux's attention
// over 4608 tokens would otherwise need 2 GB for its scores.
func HeadAttention(q, k, v *Value, scale float32, chunk int) *Value {
	if len(q.Shape) != 4 || len(k.Shape) != 4 || len(v.Shape) != 4 {
		panic(fmt.Sprintf("HeadAttention: q, k, v must be rank 4 (B, H, T, Dh), got %v, %v, %v", q.Shape, k.Shape, v.Shape))
	}
	B, H, Tq, Dh := q.Shape[0], q.Shape[1], q.Shape[2], q.Shape[3]
	Tk := k.Shape[2]
	if k.Shape[0] != B || k.Shape[1] != H || k.Shape[3] != Dh || v.Shape[0] != B || v.Shape[1] != H || v.Shape[2] != Tk || v.Shape[3] != Dh {
		panic(fmt.Sprintf("HeadAttention: inconsistent shapes q %v, k %v, v %v", q.Shape, k.Shape, v.Shape))
	}
	if chunk <= 0 || chunk >= Tq {
		chunk = Tq
	}
	var outs []*Value
	for start := 0; start < Tq; start += chunk {
		qc := q
		if chunk < Tq {
			qc = Slice(q, 2, start, min(chunk, Tq-start))
		}
		scores := MatMul(qc, k, matmul.Params{TransB: true, Scale: scale})
		outs = append(outs, MatMul(Softmax(scores), v, matmul.Params{}))
	}
	if len(outs) == 1 {
		return outs[0]
	}
	return Concat(2, outs...)
}

// FusedAttention is HeadAttention as a single operation, which is faster and
// needs less memory.  It's only for inference: Backpropagate fails if
// gradients are needed through it.
func FusedAttention(q, k, v *Value, scale float32) *Value {
	if _, err := matmul.NewAttentionGeometry(q.Shape, k.Shape, v.Shape, q.Shape); err != nil {
		panic(fmt.Sprintf("FusedAttention: %v", err))
	}
	return &Value{
		Op:    OpAttention,
		X:     []*Value{q, k, v},
		Shape: slices.Clone(q.Shape),
		Scale: scale,
	}
}

// GatedDeltaRule constructs an OpGatedDeltaRule node, Gated DeltaNet's
// linear attention over a sequence: see toolbox.Accelerator.GatedDeltaRule
// for the definition and shapes. It's only for inference.
func GatedDeltaRule(q, k, v, g, beta *Value) *Value {
	if _, _, _, _, _, err := tensor.CheckDeltaRule(q.Shape, k.Shape, v.Shape, g.Shape, beta.Shape, nil, v.Shape); err != nil {
		panic(fmt.Sprintf("GatedDeltaRule: %v", err))
	}
	return &Value{
		Op:    OpGatedDeltaRule,
		X:     []*Value{q, k, v, g, beta},
		Shape: slices.Clone(v.Shape),
	}
}

// GatedDeltaRuleState is GatedDeltaRule starting from the states s, (Hv, Dk,
// Dv), which it overwrites with the states after the last token, each time
// it's evaluated: so a sequence can be run a part at a time, with s carried
// between the parts. s must be a leaf whose tensor nothing else in the
// graph reads.
func GatedDeltaRuleState(q, k, v, g, beta, s *Value) *Value {
	if _, _, _, _, _, err := tensor.CheckDeltaRule(q.Shape, k.Shape, v.Shape, g.Shape, beta.Shape, s.Shape, v.Shape); err != nil {
		panic(fmt.Sprintf("GatedDeltaRuleState: %v", err))
	}
	return &Value{
		Op:    OpGatedDeltaRule,
		X:     []*Value{q, k, v, g, beta, s},
		Shape: slices.Clone(v.Shape),
	}
}
