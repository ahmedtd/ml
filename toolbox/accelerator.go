package toolbox

import (
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
)

// Accelerator performs the heavy tensor math for training and evaluating
// networks.
//
// Implementations:
//   - simdops.Accelerator runs on the CPU, using SIMD when available.
//   - wgpuops.Accelerator runs on the GPU via WebGPU.
//
// All tensors are passed in their natural layouts (the same layouts that
// Dense uses); any rearrangement an implementation wants for speed, such as
// transposing for contiguous inner loops, is its own business.
//
// All methods return an error if the tensor shapes are inconsistent.
type Accelerator interface {
	// Dense computes the linear part of a dense layer, a = x * transpose(w) + b:
	//
	//	a[k, i] = sum_j w[i, j] * x[k, j] + b[i]
	//
	// Shapes:
	//   - w: (OutputSize, InputSize)
	//   - x: (BatchSize, InputSize)
	//   - b: (OutputSize)
	//   - a: (BatchSize, OutputSize), output
	Dense(w, x, b, a *array.AF32) error

	// ReLUActivation computes z = max(z, 0) elementwise, in place.  z may have
	// any shape.
	ReLUActivation(z *array.AF32) error

	// ReLUActivationGradient computes the derivative of ReLU at z,
	// elementwise:
	//
	//	dadz[i] = 1 if z[i] > 0, else 0
	//
	// z may have any shape; dadz (output) must have the same shape.
	ReLUActivationGradient(z, dadz *array.AF32) error

	// BackpropDjdw computes the gradient of the loss with respect to a dense
	// layer's weights:
	//
	//	djdw[i, j] = sum_k djda[k, i] * dadz[k, i] * x[k, j]
	//
	// Shapes:
	//   - x: (BatchSize, InputSize), the layer input
	//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
	//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to
	//     treat it as all ones
	//   - djdw: (OutputSize, InputSize), output
	BackpropDjdw(x, djda, dadz, djdw *array.AF32) error

	// BackpropDjdb computes the gradient of the loss with respect to a dense
	// layer's biases:
	//
	//	djdb[i] = sum_k djda[k, i] * dadz[k, i]
	//
	// Shapes:
	//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
	//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to
	//     treat it as all ones
	//   - djdb: (OutputSize) or (OutputSize, 1), output
	BackpropDjdb(djda, dadz, djdb *array.AF32) error

	// BackpropDjdx computes the gradient of the loss with respect to a dense
	// layer's input:
	//
	//	djdx[k, j] = sum_i djda[k, i] * dadz[k, i] * w[i, j]
	//
	// Shapes:
	//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
	//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to
	//     treat it as all ones
	//   - w: (OutputSize, InputSize), the layer weights
	//   - djdx: (BatchSize, InputSize), output
	BackpropDjdx(djda, dadz, w, djdx *array.AF32) error

	// Conv2D computes a 2D convolution (strictly, a cross-correlation, as is
	// conventional) plus bias:
	//
	//	y[n, oh, ow, co] = b[co] + sum_{kh, kw, ci} w[co, kh, kw, ci] *
	//	    x[n, oh*StrideH - PadH + kh, ow*StrideW - PadW + kw, ci]
	//
	// where out-of-bounds input pixels are zero.  See package conv for the
	// layouts.
	//
	// Shapes:
	//   - w: (Cout, KH, KW, Cin)
	//   - x: (N, H, W, Cin)
	//   - b: (Cout)
	//   - y: (N, OH, OW, Cout), output; see conv.Params.OutputSize
	Conv2D(w, x, b, y *array.AF32, p conv.Params) error

	// Conv2DBackpropDjdw computes the gradient of the loss with respect to
	// a convolution's weights:
	//
	//	djdw[co, kh, kw, ci] = sum_{n, oh, ow} djdy[n, oh, ow, co] *
	//	    x[n, oh*StrideH - PadH + kh, ow*StrideW - PadW + kw, ci]
	//
	// The bias gradient needs no separate method: it is BackpropDjdb on djdy
	// reshaped to (N*OH*OW, Cout).
	//
	// Shapes:
	//   - x: (N, H, W, Cin), the layer input
	//   - djdy: (N, OH, OW, Cout), the gradient of the loss wrt y
	//   - djdw: (Cout, KH, KW, Cin), output
	Conv2DBackpropDjdw(x, djdy, djdw *array.AF32, p conv.Params) error

	// Conv2DBackpropDjdx computes the gradient of the loss with respect to
	// a convolution's input:
	//
	//	djdx[n, ih, iw, ci] = sum over (kh, kw, co), and (oh, ow) such that
	//	    ih = oh*StrideH - PadH + kh and iw = ow*StrideW - PadW + kw, of
	//	    djdy[n, oh, ow, co] * w[co, kh, kw, ci]
	//
	// Shapes:
	//   - djdy: (N, OH, OW, Cout), the gradient of the loss wrt y
	//   - w: (Cout, KH, KW, Cin), the layer weights
	//   - djdx: (N, H, W, Cin), output
	Conv2DBackpropDjdx(djdy, w, djdx *array.AF32, p conv.Params) error
}
