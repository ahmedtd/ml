// Package simdops implements tensor operations on the CPU, using simd/archsimd
// when built with GOEXPERIMENT=simd on amd64, and plain Go loops otherwise.
package simdops

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/array"
)

// Accelerator runs tensor operations on the CPU.  It holds no state; the zero
// value is ready to use.
type Accelerator struct{}

// DenseDot2 computes sum(x[i] * y[i]).  x and y must have the same length.
func DenseDot2(x, y []float32) float32 {
	if len(x) != len(y) {
		panic("mismatched length")
	}
	return denseDot2SIMD(x, y)
}

// DenseDot3 computes sum(x[i] * y[i] * z[i]).  x, y, and z must have the same
// length.
func DenseDot3(x, y, z []float32) float32 {
	if len(x) != len(y) || len(x) != len(z) {
		panic("all input slices must have the same length")
	}
	return denseDot3SIMD(x, y, z)
}

// Dense computes the linear part of a dense layer, a = x * transpose(w) + b:
//
//	a[k, i] = sum_j w[i, j] * x[k, j] + b[i]
//
// Shapes:
//   - w: (OutputSize, InputSize)
//   - x: (BatchSize, InputSize)
//   - b: (OutputSize)
//   - a: (BatchSize, OutputSize), output
func (Accelerator) Dense(w, x, b, a *array.AF32) error {
	if err := array.CheckRank("w", w, 2); err != nil {
		return err
	}
	if err := array.CheckRank("x", x, 2); err != nil {
		return err
	}
	outputSize, inputSize := w.Shape[0], w.Shape[1]
	batchSize := x.Shape[0]
	if err := array.CheckShape("x", x, batchSize, inputSize); err != nil {
		return err
	}
	if err := array.CheckShape("b", b, outputSize); err != nil {
		return err
	}
	if err := array.CheckShape("a", a, batchSize, outputSize); err != nil {
		return err
	}

	for k := 0; k < batchSize; k++ {
		xRow := x.V[k*inputSize : k*inputSize+inputSize]
		aRow := a.V[k*outputSize : k*outputSize+outputSize]
		for i := range aRow {
			aRow[i] = denseDot2SIMD(w.V[i*inputSize:i*inputSize+inputSize], xRow) + b.V[i]
		}
	}
	return nil
}

// ReLUActivation computes z = max(z, 0) elementwise, in place.  z may have any
// shape.
func (Accelerator) ReLUActivation(z *array.AF32) error {
	if err := array.CheckStorage("z", z); err != nil {
		return err
	}
	reluActivation(z.V)
	return nil
}

// ReLUActivationGradient computes the derivative of ReLU at z, elementwise:
//
//	dadz[i] = 1 if z[i] > 0, else 0
//
// z may have any shape; dadz (output) must have the same shape.
func (Accelerator) ReLUActivationGradient(z, dadz *array.AF32) error {
	if err := array.CheckStorage("z", z); err != nil {
		return err
	}
	if err := array.CheckShape("dadz", dadz, z.Shape...); err != nil {
		return err
	}
	dadzV := dadz.V[:len(z.V)]
	for i, v := range z.V {
		if v > 0 {
			dadzV[i] = 1
		} else {
			dadzV[i] = 0
		}
	}
	return nil
}

// BackpropDjdw computes the gradient of the loss with respect to a dense
// layer's weights:
//
//	djdw[i, j] = sum_k djdaT[i, k] * dadzT[i, k] * xT[j, k]
//
// Shapes:
//   - xT: (InputSize, BatchSize), the transposed layer input
//   - djdaT: (OutputSize, BatchSize), the transposed gradient of the loss wrt a
//   - dadzT: (OutputSize, BatchSize), the transposed activation gradient
//   - djdw: (OutputSize, InputSize), output
func (Accelerator) BackpropDjdw(xT, djdaT, dadzT, djdw *array.AF32) error {
	if err := array.CheckRank("xT", xT, 2); err != nil {
		return err
	}
	if err := array.CheckRank("djdaT", djdaT, 2); err != nil {
		return err
	}
	inputSize, batchSize := xT.Shape[0], xT.Shape[1]
	outputSize := djdaT.Shape[0]
	if err := array.CheckShape("djdaT", djdaT, outputSize, batchSize); err != nil {
		return err
	}
	if dadzT != nil {
		if err := array.CheckShape("dadzT", dadzT, outputSize, batchSize); err != nil {
			return err
		}
	}
	if err := array.CheckShape("djdw", djdw, outputSize, inputSize); err != nil {
		return err
	}

	// With an activation gradient, djdz = djda ⊙ dadz is the same for every
	// column of djdw, so compute it once per row rather than in the inner
	// loop.
	var djdzRow []float32
	if dadzT != nil {
		djdzRow = make([]float32, batchSize)
	}

	for i := 0; i < outputSize; i++ {
		gRow := djdaT.V[i*batchSize : i*batchSize+batchSize]
		if dadzT != nil {
			dadzRow := dadzT.V[i*batchSize : i*batchSize+batchSize]
			for k := range djdzRow {
				djdzRow[k] = gRow[k] * dadzRow[k]
			}
			gRow = djdzRow
		}
		djdwRow := djdw.V[i*inputSize : i*inputSize+inputSize]
		for j := range djdwRow {
			djdwRow[j] = denseDot2SIMD(gRow, xT.V[j*batchSize:j*batchSize+batchSize])
		}
	}
	return nil
}

// BackpropDjdb computes the gradient of the loss with respect to a dense
// layer's biases:
//
//	djdb[i] = sum_k djdaT[i, k] * dadzT[i, k]
//
// Shapes:
//   - djdaT: (OutputSize, BatchSize), the transposed gradient of the loss wrt a
//   - dadzT: (OutputSize, BatchSize), the transposed activation gradient
//   - djdb: (OutputSize) or (OutputSize, 1), output
func (Accelerator) BackpropDjdb(djdaT, dadzT, djdb *array.AF32) error {
	if err := array.CheckRank("djdaT", djdaT, 2); err != nil {
		return err
	}
	outputSize, batchSize := djdaT.Shape[0], djdaT.Shape[1]
	if dadzT != nil {
		if err := array.CheckShape("dadzT", dadzT, outputSize, batchSize); err != nil {
			return err
		}
	}
	if array.CheckShape("djdb", djdb, outputSize) != nil && array.CheckShape("djdb", djdb, outputSize, 1) != nil {
		return fmt.Errorf("djdb has shape %v, want [%d] or [%d 1]", djdb.Shape, outputSize, outputSize)
	}

	for i := 0; i < outputSize; i++ {
		djdaRow := djdaT.V[i*batchSize : i*batchSize+batchSize]
		if dadzT == nil {
			var sum float32
			for _, v := range djdaRow {
				sum += v
			}
			djdb.V[i] = sum
			continue
		}
		djdb.V[i] = denseDot2SIMD(djdaRow, dadzT.V[i*batchSize:i*batchSize+batchSize])
	}
	return nil
}

// BackpropDjdx computes the gradient of the loss with respect to a dense
// layer's input:
//
//	djdx[k, j] = sum_i djda[k, i] * dadz[k, i] * wT[j, i]
//
// Shapes:
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient
//   - wT: (InputSize, OutputSize), the transposed layer weights
//   - djdx: (BatchSize, InputSize), output
func (Accelerator) BackpropDjdx(djda, dadz, wT, djdx *array.AF32) error {
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	if err := array.CheckRank("wT", wT, 2); err != nil {
		return err
	}
	batchSize, outputSize := djda.Shape[0], djda.Shape[1]
	inputSize := wT.Shape[0]
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
	}
	if err := array.CheckShape("wT", wT, inputSize, outputSize); err != nil {
		return err
	}
	if err := array.CheckShape("djdx", djdx, batchSize, inputSize); err != nil {
		return err
	}

	// As in BackpropDjdw, compute djdz = djda ⊙ dadz once per row.
	var djdzRow []float32
	if dadz != nil {
		djdzRow = make([]float32, outputSize)
	}

	for k := 0; k < batchSize; k++ {
		gRow := djda.V[k*outputSize : k*outputSize+outputSize]
		if dadz != nil {
			dadzRow := dadz.V[k*outputSize : k*outputSize+outputSize]
			for i := range djdzRow {
				djdzRow[i] = gRow[i] * dadzRow[i]
			}
			gRow = djdzRow
		}
		djdxRow := djdx.V[k*inputSize : k*inputSize+inputSize]
		for j := range djdxRow {
			djdxRow[j] = denseDot2SIMD(gRow, wT.V[j*outputSize:j*outputSize+outputSize])
		}
	}
	return nil
}
