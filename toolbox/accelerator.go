package toolbox

import (
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Tensor is a tensor stored by an Accelerator.  See tensor.Tensor.
type Tensor = tensor.Tensor

// DType is the storage type of a tensor's elements.
type DType = tensor.DType

// Accelerator stores tensors and performs the heavy tensor math for training
// and evaluating networks.
//
// Implementations:
//   - simdops.Accelerator runs on the CPU, using SIMD when available.
//   - wgpuops.Accelerator runs on the GPU via WebGPU.
//
// Tensors live in the accelerator's memory (for the GPU, in GPU buffers), and
// only move to or from the host through Upload and Download.  A training step
// therefore only needs to upload its input batch and labels; the weights,
// activations, gradients, and optimizer state stay put.  Operations may run
// asynchronously: an operation's effects are only guaranteed to be visible
// to the host once a later Download returns.
//
// All tensors are in their natural row-major layouts, and all methods return
// an error if the tensor shapes are inconsistent.  An operation's output must
// not also be one of its inputs (wgpuops can't bind a buffer as both).
//
// Gradient methods (BackpropDjdw, ReLUBackprop, ...) add their result into
// their output rather than overwriting it, since a value that feeds several
// operations receives the sum of their gradient contributions.
//
// Broadcasting: where a method says an operand is broadcast, its shape must
// be a suffix of the other operand's shape (see tensor.CheckSuffix), and it
// is repeated along the leading dimensions.  For example, a bias (D) over
// activations (B, T, D), or an attention mask (T, T) over scores
// (B, H, T, T).
type Accelerator interface {
	// Alloc allocates a zero-filled tensor of the given shape.
	Alloc(shape ...int) (Tensor, error)

	// Alloc16 allocates a zero-filled tensor that stores its elements in a
	// 16-bit format, dtype tensor.F16 or tensor.BF16, taking half the memory.
	// 16-bit tensors are meant for large frozen weights: they are accepted
	// only as the w operand of Dense, BackpropDjdx, and Embedding, which
	// compute in float32.  Every other operand of every operation must be
	// F32.
	Alloc16(dtype DType, shape ...int) (Tensor, error)

	// Alloc8 allocates a zero-filled tensor.F8E4M3 tensor, taking a quarter
	// of the memory.  It's accepted exactly where 16-bit tensors are.
	Alloc8(shape ...int) (Tensor, error)

	// AllocQuant allocates a zero-filled tensor in a block-quantized format,
	// dtype tensor.Q8_0, Q4_K or Q6_K, whose last dimension must be a whole
	// number of blocks (see tensor.DType.Block).  It's accepted exactly
	// where 16-bit tensors are.
	AllocQuant(dtype DType, shape ...int) (Tensor, error)

	// Free releases t's memory.  t must not be used afterward.
	Free(t Tensor)

	// Reshape gives t's storage, contents and dtype a new shape with the
	// same number of elements, without copying.  It takes ownership: t must
	// not be used afterward, and the result is freed instead.
	Reshape(t Tensor, shape ...int) (Tensor, error)

	// Upload16 copies src, raw 16-bit values in dst's format (as stored in
	// an F16 or BF16 safetensors file), into dst, a 16-bit tensor with
	// len(src) elements.  src may be reused as soon as Upload16 returns.
	Upload16(dst Tensor, src []uint16) error

	// Upload8 is Upload16 for a tensor from Alloc8, with src as stored in an
	// F8_E4M3 safetensors file.
	Upload8(dst Tensor, src []uint8) error

	// UploadQuant is Upload16 for a tensor from AllocQuant, with src its
	// blocks as stored in a GGUF file.
	UploadQuant(dst Tensor, src []byte) error

	// Upload copies src from the host into dst, which must have the same
	// shape.  src may be reused as soon as Upload returns.
	Upload(dst Tensor, src *array.AF32) error

	// Download copies src to the host, into dst, which must have the same
	// shape.  It waits for all previously requested operations to finish.
	// A 16-bit, 8-bit or quantized src is converted to float32 (exactly,
	// but for a quantized src's rounding of its scales' products).
	Download(dst *array.AF32, src Tensor) error

	// Zero sets every element of t to 0.
	Zero(t Tensor) error

	// Copy copies src into dst.  They must have the same number of elements,
	// but may differ in shape (making Copy a reshape).
	Copy(dst, src Tensor) error

	// Add computes y = a + b elementwise, broadcasting b.  y must have a's
	// shape.  The gradient with respect to b, if broadcast, is BackpropDjdb.
	Add(a, b, y Tensor) error

	// Mul computes y = a * b elementwise, broadcasting b.  y must have a's
	// shape.
	Mul(a, b, y Tensor) error

	// MulAddInto computes dst += a * b elementwise, broadcasting b.  dst must
	// have a's shape.  This is the gradient of Mul with respect to a, given
	// the output gradient as a.
	MulAddInto(a, b, dst Tensor) error

	// MulSumInto adds the products a * b, summed over the leading dimensions
	// that dst lacks, into dst:
	//
	//	dst[j...] += sum_{k...} a[k..., j...] * b[k..., j...]
	//
	// a and b must have the same shape, and dst a suffix of it.  This is the
	// gradient of Mul with respect to a broadcast b.
	MulSumInto(a, b, dst Tensor) error

	// Activation computes y = f(x) elementwise.  See package act.  x and y
	// must have the same shape.
	Activation(f act.Activation, x, y Tensor) error

	// ActivationBackprop computes djdx += djdy * f'(x) elementwise.  x, djdy,
	// and djdx must have the same shape.
	ActivationBackprop(f act.Activation, x, djdy, djdx Tensor) error

	// MatMul computes a batched matrix product.  See package matmul for the
	// definition and shapes.  y must not be a or b.
	MatMul(a, b, y Tensor, p matmul.Params) error

	// Attention computes scaled dot-product attention, without a mask:
	//
	//	y = softmax(scale * q kᵀ) v
	//
	// for each of a batch of heads.  It's the same as a MatMul, a Softmax and
	// another MatMul, but needs less memory than their intermediate results,
	// and can be faster.  It has no gradient operation of its own: autograd
	// makes its gradient from the others.
	//
	// Shapes, with the same batch dimensions everywhere:
	//   - q, y: (Batch..., Tq, D)
	//   - k, v: (Batch..., Tk, D)
	//
	// y must not be q, k or v.
	Attention(q, k, v, y Tensor, scale float32) error

	// Permute rearranges the axes of x into y, which must have the permuted
	// shape (see tensor.PermuteShape):
	//
	//	y[i_0, ..., i_{r-1}] = x[j...] where j[perm[d]] = i_d
	//
	// That is, axis d of y is axis perm[d] of x.  If accumulate, it adds into
	// y instead of overwriting it; permuting a gradient by
	// tensor.InversePermutation(perm) with accumulate set is Permute's
	// backward pass.  The rank must be at most tensor.MaxPermuteRank.
	Permute(x, y Tensor, perm []int, accumulate bool) error

	// Slice copies the block of x that starts at start along axis into y,
	// which has x's shape except along axis:
	//
	//	y[..., i, ...] = x[..., start+i, ...]
	//
	// With accumulate, it adds into y instead.  SliceInto with accumulate
	// set is Slice's backward pass.
	Slice(x, y Tensor, axis, start int, accumulate bool) error

	// SliceInto is the reverse of Slice: it writes x into the block of y
	// that starts at start along axis, leaving the rest of y as it was:
	//
	//	y[..., start+i, ...] = x[..., i, ...]
	//
	// With accumulate, it adds into the block instead.  x has y's shape
	// except along axis.  Concatenation is a SliceInto per input.
	SliceInto(x, y Tensor, axis, start int, accumulate bool) error

	// Rope applies rotary position embeddings: it rotates each pair of
	// adjacent features (x[2j], x[2j+1]) of each head by an angle θ[t, j]
	// that depends on the position t, given as cos θ and sin θ:
	//
	//	y[t, h, 2j]   = cos θ[t, j] x[t, h, 2j] - sin θ[t, j] x[t, h, 2j+1]
	//	y[t, h, 2j+1] = sin θ[t, j] x[t, h, 2j] + cos θ[t, j] x[t, h, 2j+1]
	//
	// This is Flux's (and many LLMs') RoPE, with interleaved pairs.  With
	// inverse, it rotates by -θ instead, which is the backward pass, and with
	// accumulate, it adds into y.
	//
	// Shapes:
	//   - x, y: (Batch..., T, H, D), with D even
	//   - cos, sin: (T, D/2)
	Rope(x, cos, sin, y Tensor, inverse, accumulate bool) error

	// GatedDeltaRule computes the gated delta rule, the recurrence of Gated
	// DeltaNet's linear attention (as in Qwen3.5), over a sequence of T
	// tokens in order.  Each value head h has a state S (Dk, Dv); for each
	// token t, with q, k from key head h / (Hv/Hk):
	//
	//	S = exp(g[t, h]) S
	//	S = S + k[t] ⊗ beta[t, h] (v[t, h] - Sᵀ k[t])
	//	y[t, h] = Sᵀ q[t]
	//
	// The states start at zero, or, if s isn't nil, at s, (Hv, Dk, Dv),
	// into which the states after the last token are then written: so a
	// sequence can be run a part at a time.  g is a log decay, at most 0.
	// Dk must be at most 128.  It has no gradient operation.
	//
	// Shapes:
	//   - q, k: (T, Hk, Dk)
	//   - v, y: (T, Hv, Dv), with Hv a multiple of Hk
	//   - g, beta: (T, Hv)
	//   - s: (Hv, Dk, Dv), or nil
	GatedDeltaRule(q, k, v, g, beta, s, y Tensor) error

	// LSTM computes the recurrence of a one-directional LSTM layer over each
	// of a batch of sequences of T steps, given z, its inputs' part of the
	// gates, which is a Dense of the inputs (see autograd.LSTM).  With h and
	// c starting at zero, and the four H-wide parts of a gate vector being
	// i, f, g and o, as in PyTorch, for each step t in order:
	//
	//	(i, f, g, o) = z[t] + h * transpose(w)
	//	c = σ(f) c + σ(i) tanh(g)
	//	h = σ(o) tanh(c)
	//	y[t] = h
	//
	// With reverse, the steps go from T-1 down to 0 instead, as in the
	// second direction of a bidirectional LSTM; y[t] is still step t's
	// output.  H must be at most 1024.  It has no gradient operation.
	//
	// Shapes:
	//   - z: (Batch..., T, 4H)
	//   - w: (4H, H)
	//   - y: (Batch..., T, H), output; it must not be z or w
	LSTM(z, w, y Tensor, reverse bool) error

	// Softmax computes y = softmax(x) over the last axis:
	//
	//	y[k..., i] = exp(x[k..., i]) / sum_j exp(x[k..., j])
	//
	// x and y must have the same shape, of rank at least 1.
	Softmax(x, y Tensor) error

	// SoftmaxBackprop adds the gradient of the loss with respect to the
	// input of a Softmax into djdx, given its output y:
	//
	//	djdx[k..., i] += y[k..., i] * (djdy[k..., i] - sum_j djdy[k..., j] * y[k..., j])
	//
	// y, djdy, and djdx must have the same shape.
	SoftmaxBackprop(y, djdy, djdx Tensor) error

	// Normalize normalizes x over its last axis, without any affine
	// transform.  If center, it is LayerNorm:
	//
	//	y = (x - mean(x)) / sqrt(mean((x - mean(x))^2) + eps)
	//
	// and otherwise RMSNorm:
	//
	//	y = x / sqrt(mean(x^2) + eps)
	//
	// x and y must have the same shape, of rank at least 1.
	Normalize(x, y Tensor, eps float32, center bool) error

	// NormalizeBackprop adds the gradient of the loss with respect to the
	// input of a Normalize into djdx, recomputing the statistics from x.
	// With n the length of the last axis, xhat the Normalize output, and
	// rstd its scale factor:
	//
	//	djdx += rstd * (djdy - mean(djdy) - xhat * mean(djdy * xhat))   if center
	//	djdx += rstd * (djdy - xhat * mean(djdy * xhat))                otherwise
	//
	// x, djdy, and djdx must have the same shape.
	NormalizeBackprop(x, djdy, djdx Tensor, eps float32, center bool) error

	// AddInto computes dst += src elementwise.  They must have the same
	// number of elements, but may differ in shape (as for Copy).
	AddInto(dst, src Tensor) error

	// ReLU computes y = max(x, 0) elementwise.  x and y must have the same
	// shape.
	ReLU(x, y Tensor) error

	// ReLUBackprop adds the gradient of the loss with respect to the input
	// of a ReLU into djdx:
	//
	//	djdx[i] += djdy[i] if x[i] > 0
	//
	// x, djdy, and djdx must have the same shape.
	ReLUBackprop(x, djdy, djdx Tensor) error

	// Dense computes the linear part of a dense layer, y = x * transpose(w) + b:
	//
	//	y[k, i] = sum_j w[i, j] * x[k, j] + b[i]
	//
	// x and y may have any number of leading dimensions (at least one),
	// which are flattened into the batch; for example, x (B, T, InputSize)
	// for a sequence model.  The same goes for BackpropDjdw and
	// BackpropDjdx.
	//
	// Shapes:
	//   - w: (OutputSize, InputSize)
	//   - x: (BatchSize..., InputSize)
	//   - b: (OutputSize)
	//   - y: (BatchSize..., OutputSize), output
	//
	// w may be 16-bit (F16 or BF16), 8-bit (F8E4M3) or quantized.
	Dense(w, x, b, y Tensor) error

	// BackpropDjdw adds the gradient of the loss with respect to a dense
	// layer's weights into djdw:
	//
	//	djdw[i, j] += sum_k djdy[k, i] * x[k, j]
	//
	// Shapes:
	//   - x: (BatchSize..., InputSize), the layer input
	//   - djdy: (BatchSize..., OutputSize), the gradient of the loss wrt y
	//   - djdw: (OutputSize, InputSize), output
	BackpropDjdw(x, djdy, djdw Tensor) error

	// BackpropDjdb adds the gradient of the loss with respect to a
	// broadcast operand, such as a layer's biases, into djdb, summing djdy
	// over the leading dimensions that djdb lacks:
	//
	//	djdb[i...] += sum_{k...} djdy[k..., i...]
	//
	// This serves dense layers, with djdy (BatchSize, OutputSize), conv
	// layers, with djdy (N, OH, OW, Cout), and Add's broadcast operand.
	//
	// Shapes:
	//   - djdy: (..., OutputShape...), the gradient of the loss wrt y
	//   - djdb: (OutputShape...), a suffix of djdy's shape; output
	BackpropDjdb(djdy, djdb Tensor) error

	// BackpropDjdx adds the gradient of the loss with respect to a dense
	// layer's input into djdx:
	//
	//	djdx[k, j] += sum_i djdy[k, i] * w[i, j]
	//
	// Shapes:
	//   - djdy: (BatchSize..., OutputSize), the gradient of the loss wrt y
	//   - w: (OutputSize, InputSize), the layer weights
	//   - djdx: (BatchSize..., InputSize), output
	//
	// w may be 16-bit, 8-bit or quantized, so that gradients can flow through frozen
	// weights to trainable values before them.
	BackpropDjdx(djdy, w, djdx Tensor) error

	// Conv2D computes a 2D convolution (strictly, a cross-correlation, as is
	// conventional) plus bias:
	//
	//	y[n, oh, ow, co] = b[co] + sum_{kh, kw, ci} w[co, kh, kw, ci] *
	//	    x[n, oh*StrideH - PadH + kh, ow*StrideW - PadW + kw, ci]
	//
	// where out-of-bounds input pixels are zero.  See package conv for the
	// layouts.  The bias gradient is BackpropDjdb.
	//
	// Shapes:
	//   - w: (Cout, KH, KW, Cin)
	//   - x: (N, H, W, Cin)
	//   - b: (Cout)
	//   - y: (N, OH, OW, Cout), output; see conv.Params.OutputSize
	Conv2D(w, x, b, y Tensor, p conv.Params) error

	// Conv2DBackpropDjdw adds the gradient of the loss with respect to a
	// convolution's weights into djdw:
	//
	//	djdw[co, kh, kw, ci] += sum_{n, oh, ow} djdy[n, oh, ow, co] *
	//	    x[n, oh*StrideH - PadH + kh, ow*StrideW - PadW + kw, ci]
	//
	// Shapes:
	//   - x: (N, H, W, Cin), the layer input
	//   - djdy: (N, OH, OW, Cout), the gradient of the loss wrt y
	//   - djdw: (Cout, KH, KW, Cin), output
	Conv2DBackpropDjdw(x, djdy, djdw Tensor, p conv.Params) error

	// Conv2DBackpropDjdx adds the gradient of the loss with respect to a
	// convolution's input into djdx:
	//
	//	djdx[n, ih, iw, ci] += sum over (kh, kw, co), and (oh, ow) such that
	//	    ih = oh*StrideH - PadH + kh and iw = ow*StrideW - PadW + kw, of
	//	    djdy[n, oh, ow, co] * w[co, kh, kw, ci]
	//
	// Shapes:
	//   - djdy: (N, OH, OW, Cout), the gradient of the loss wrt y
	//   - w: (Cout, KH, KW, Cin), the layer weights
	//   - djdx: (N, H, W, Cin), output
	Conv2DBackpropDjdx(djdy, w, djdx Tensor, p conv.Params) error

	// Embedding looks up a row of the table w for each token ID:
	//
	//	y[k..., :] = w[ids[k...], :]
	//
	// The IDs are float32s holding integers (exact up to 2^24).  An ID that
	// isn't an integer in [0, VocabSize) gives a row of zeros.
	//
	// Shapes:
	//   - w: (VocabSize, Dim)
	//   - ids: any shape
	//   - y: ids.Shape ++ (Dim), output
	//
	// w may be 16-bit (F16 or BF16), 8-bit (F8E4M3) or quantized.
	Embedding(w, ids, y Tensor) error

	// EmbeddingBackpropDjdw adds the gradient of the loss with respect to an
	// embedding table into djdw.  Each token's output gradient goes into its
	// row, so a row used by several tokens receives the sum:
	//
	//	djdw[ids[k...], :] += djdy[k..., :]
	//
	// Tokens with invalid IDs (see Embedding) contribute nothing.
	//
	// Shapes:
	//   - ids: any shape
	//   - djdy: ids.Shape ++ (Dim), the gradient of the loss wrt y
	//   - djdw: (VocabSize, Dim), output
	EmbeddingBackpropDjdw(ids, djdy, djdw Tensor) error

	// SparseCategoricalCrossEntropyLossGradient computes (overwriting, not
	// adding into djda) the gradient of the mean sparse categorical
	// cross-entropy loss with respect to the logits a.  See the host-side
	// SparseCategoricalCrossEntropyLossGradient for the definition.
	//
	// Shapes:
	//   - y: (BatchSize), the class labels, as float32 integers
	//   - a: (BatchSize, NumClasses), the logits
	//   - djda: (BatchSize, NumClasses), output
	SparseCategoricalCrossEntropyLossGradient(y, a, djda Tensor) error

	// AdamUpdate applies one step of the Adam optimizer to the parameter p,
	// given its gradient g and moment estimates m and v (all the same shape):
	//
	//	m = beta1*m + (1-beta1)*g
	//	v = beta2*v + (1-beta2)*g*g
	//	p -= alphaT * m / (sqrt(v) + epsilon)
	//
	// alphaT is the step size with the bias corrections folded in.
	AdamUpdate(p, g, m, v Tensor, alphaT, beta1, beta2, epsilon float32) error
}
