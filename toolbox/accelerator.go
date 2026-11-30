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
	//	djdw[i, j] = sum_k djdaT[i, k] * dadzT[i, k] * xT[j, k]
	//
	// Shapes:
	//   - xT: (InputSize, BatchSize), the transposed layer input
	//   - djdaT: (OutputSize, BatchSize), the transposed gradient of the loss wrt a
	//   - dadzT: (OutputSize, BatchSize), the transposed activation gradient,
	//     or nil to treat it as all ones
	//   - djdw: (OutputSize, InputSize), output
	BackpropDjdw(xT, djdaT, dadzT, djdw *array.AF32) error

	// BackpropDjdb computes the gradient of the loss with respect to a dense
	// layer's biases:
	//
	//	djdb[i] = sum_k djdaT[i, k] * dadzT[i, k]
	//
	// Shapes:
	//   - djdaT: (OutputSize, BatchSize), the transposed gradient of the loss wrt a
	//   - dadzT: (OutputSize, BatchSize), the transposed activation gradient,
	//     or nil to treat it as all ones
	//   - djdb: (OutputSize) or (OutputSize, 1), output
	BackpropDjdb(djdaT, dadzT, djdb *array.AF32) error

	// BackpropDjdx computes the gradient of the loss with respect to a dense
	// layer's input:
	//
	//	djdx[k, j] = sum_i djda[k, i] * dadz[k, i] * wT[j, i]
	//
	// Shapes:
	//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
	//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to
	//     treat it as all ones
	//   - wT: (InputSize, OutputSize), the transposed layer weights
	//   - djdx: (BatchSize, InputSize), output
	BackpropDjdx(djda, dadz, wT, djdx *array.AF32) error
}
