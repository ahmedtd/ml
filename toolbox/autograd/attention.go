package autograd

import (
	"fmt"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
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
// needs less memory.  The scores aren't kept for Backpropagate, which computes
// them again, a chunk of queries at a time.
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

// attentionGradScores is about how many attention scores attentionBackprop
// computes at once: 128 MiB of them, WebGPU's default limit for a binding.  It
// has three tensors of that size.  (It's only a variable for tests.)
var attentionGradScores = 1 << 25

// attentionGradTile is what the number of queries in attentionBackprop's
// chunks is a multiple of, but for the last: the GPU accelerators' largest
// tiles.
const attentionGradTile = 128

// attentionBackprop adds the gradients of an OpAttention node into its
// inputs' DJDY.  With S = scale Q Kᵀ, P = softmax(S) and Y = P V,
//
//	dV = Pᵀ dY    dP = dY Vᵀ    dQ = scale dS K    dK = scale dSᵀ Q
//
// and dS from dP by SoftmaxBackprop.  Each query has its own rows of S, P, dP
// and dS, so it's computed for a chunk of queries at a time, adding up dV and
// dK, without ever holding all of the scores.
func attentionBackprop(acc toolbox.Accelerator, cur *Value, needsGrad map[*Value]bool) (err error) {
	q, k, v := cur.X[0], cur.X[1], cur.X[2]
	needQK := needsGrad[q] || needsGrad[k]
	rank := len(q.Shape)
	axis := rank - 2 // of the queries
	batch, tq, tk := tensor.Size(q.Shape[:axis]), q.Shape[axis], k.Shape[axis]
	if tensor.Size(q.Shape) == 0 {
		return nil
	}
	chunk := max(attentionGradScores/(batch*tk)/attentionGradTile, 1) * attentionGradTile
	chunk = min(chunk, tq)

	var temps []toolbox.Tensor
	free := func() {
		for _, t := range temps {
			acc.Free(t)
		}
		temps = nil
	}
	defer free()
	// alloc allocates a tensor with n queries, each a row of length d.
	alloc := func(n, d int) toolbox.Tensor {
		if err != nil {
			return nil
		}
		shape := slices.Clone(q.Shape)
		shape[axis], shape[axis+1] = n, d
		var t toolbox.Tensor
		if t, err = acc.Alloc(shape...); err == nil {
			temps = append(temps, t)
		}
		return t
	}

	// scores holds S, and then dP.  qc, dyc and dqc are the chunk's parts of
	// Q, dY and dQ, if it isn't all of them.
	var scores, probs, dScores, qc, dyc, dqc toolbox.Tensor
	size := 0 // of the chunk they're allocated for
	for start := 0; start < tq; start += chunk {
		n := min(chunk, tq-start)
		if n != size {
			free()
			size = n
			d := q.Shape[axis+1]
			scores, probs = alloc(n, tk), alloc(n, tk)
			if needQK {
				dScores = alloc(n, tk)
			}
			qc, dyc, dqc = q.Y, cur.DJDY, q.DJDY
			if n < tq {
				qc, dyc = alloc(n, d), alloc(n, d)
				if needsGrad[q] {
					dqc = alloc(n, d)
				}
			}
			if err != nil {
				return fmt.Errorf("while allocating attention's working memory: %w", err)
			}
		}
		if n < tq {
			if err := acc.Slice(q.Y, qc, axis, start, false); err != nil {
				return err
			}
			if err := acc.Slice(cur.DJDY, dyc, axis, start, false); err != nil {
				return err
			}
		}
		if err := acc.MatMul(qc, k.Y, scores, matmul.Params{TransB: true, Scale: cur.Scale}); err != nil {
			return err
		}
		if err := acc.Softmax(scores, probs); err != nil {
			return err
		}
		if needsGrad[v] {
			if err := acc.MatMul(probs, dyc, v.DJDY, matmul.Params{TransA: true, Accumulate: true}); err != nil {
				return err
			}
		}
		if !needQK {
			continue
		}
		if err := acc.MatMul(dyc, v.Y, scores, matmul.Params{TransB: true}); err != nil {
			return err
		}
		if err := acc.Zero(dScores); err != nil {
			return err
		}
		if err := acc.SoftmaxBackprop(probs, scores, dScores); err != nil {
			return err
		}
		if needsGrad[k] {
			if err := acc.MatMul(dScores, qc, k.DJDY, matmul.Params{TransA: true, Scale: cur.Scale, Accumulate: true}); err != nil {
				return err
			}
		}
		if needsGrad[q] {
			// All of dQ is accumulated into, but a chunk of it is computed
			// on its own first.
			if err := acc.MatMul(dScores, k.Y, dqc, matmul.Params{Scale: cur.Scale, Accumulate: n == tq}); err != nil {
				return err
			}
			if n < tq {
				if err := acc.SliceInto(dqc, q.DJDY, axis, start, true); err != nil {
					return err
				}
			}
		}
	}
	return nil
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
