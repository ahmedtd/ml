package toolbox

import (
	"github.com/ahmedtd/ml/toolbox/array"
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
}
