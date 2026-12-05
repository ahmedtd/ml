package toolbox

import (
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Tensor is a tensor stored by an Accelerator.  See tensor.Tensor.
type Tensor = tensor.Tensor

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
type Accelerator interface {
	// Alloc allocates a zero-filled tensor of the given shape.
	Alloc(shape ...int) (Tensor, error)

	// Free releases t's memory.  t must not be used afterward.
	Free(t Tensor)

	// Upload copies src from the host into dst, which must have the same
	// shape.  src may be reused as soon as Upload returns.
	Upload(dst Tensor, src *array.AF32) error

	// Download copies src to the host, into dst, which must have the same
	// shape.  It waits for all previously requested operations to finish.
	Download(dst *array.AF32, src Tensor) error

	// Zero sets every element of t to 0.
	Zero(t Tensor) error

	// Copy copies src into dst.  They must have the same number of elements,
	// but may differ in shape (making Copy a reshape).
	Copy(dst, src Tensor) error

	// Add computes y = a + b elementwise.  All three must have the same
	// shape.
	Add(a, b, y Tensor) error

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
	// Shapes:
	//   - w: (OutputSize, InputSize)
	//   - x: (BatchSize, InputSize)
	//   - b: (OutputSize)
	//   - y: (BatchSize, OutputSize), output
	Dense(w, x, b, y Tensor) error

	// BackpropDjdw adds the gradient of the loss with respect to a dense
	// layer's weights into djdw:
	//
	//	djdw[i, j] += sum_k djdy[k, i] * x[k, j]
	//
	// Shapes:
	//   - x: (BatchSize, InputSize), the layer input
	//   - djdy: (BatchSize, OutputSize), the gradient of the loss wrt y
	//   - djdw: (OutputSize, InputSize), output
	BackpropDjdw(x, djdy, djdw Tensor) error

	// BackpropDjdb adds the gradient of the loss with respect to a layer's
	// biases into djdb.  djdy may have any rank; the bias is broadcast over
	// all but its last dimension, which are summed over:
	//
	//	djdb[i] += sum_{k...} djdy[k..., i]
	//
	// This serves both dense layers, with djdy (BatchSize, OutputSize), and
	// conv layers, with djdy (N, OH, OW, Cout).
	//
	// Shapes:
	//   - djdy: (..., OutputSize), the gradient of the loss wrt y
	//   - djdb: (OutputSize), output
	BackpropDjdb(djdy, djdb Tensor) error

	// BackpropDjdx adds the gradient of the loss with respect to a dense
	// layer's input into djdx:
	//
	//	djdx[k, j] += sum_i djdy[k, i] * w[i, j]
	//
	// Shapes:
	//   - djdy: (BatchSize, OutputSize), the gradient of the loss wrt y
	//   - w: (OutputSize, InputSize), the layer weights
	//   - djdx: (BatchSize, InputSize), output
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
