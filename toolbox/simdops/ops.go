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
//	djdw[i, j] = sum_k djda[k, i] * dadz[k, i] * x[k, j]
//
// Shapes:
//   - x: (BatchSize, InputSize), the layer input
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to treat
//     it as all ones
//   - djdw: (OutputSize, InputSize), output
func (Accelerator) BackpropDjdw(x, djda, dadz, djdw *array.AF32) error {
	if err := array.CheckRank("x", x, 2); err != nil {
		return err
	}
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	batchSize, inputSize := x.Shape[0], x.Shape[1]
	outputSize := djda.Shape[1]
	if err := array.CheckShape("djda", djda, batchSize, outputSize); err != nil {
		return err
	}
	var dadzV []float32
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
		dadzV = dadz.V
	}
	if err := array.CheckShape("djdw", djdw, outputSize, inputSize); err != nil {
		return err
	}

	// Each djdw[i, j] is a dot product over the batch, so transpose djdz =
	// djda ⊙ dadz and x to make the batch index the contiguous one in both.
	djdzTBuf := getScratch(outputSize * batchSize)
	defer putScratch(djdzTBuf)
	djdzT := *djdzTBuf
	transposeMul(djdzT, djda.V, dadzV, batchSize, outputSize)

	xTBuf := getScratch(inputSize * batchSize)
	defer putScratch(xTBuf)
	xT := *xTBuf
	transposeMul(xT, x.V, nil, batchSize, inputSize)

	for i := 0; i < outputSize; i++ {
		djdzRow := djdzT[i*batchSize : i*batchSize+batchSize]
		djdwRow := djdw.V[i*inputSize : i*inputSize+inputSize]
		for j := range djdwRow {
			djdwRow[j] = denseDot2SIMD(djdzRow, xT[j*batchSize:j*batchSize+batchSize])
		}
	}
	return nil
}

// BackpropDjdb computes the gradient of the loss with respect to a dense
// layer's biases:
//
//	djdb[i] = sum_k djda[k, i] * dadz[k, i]
//
// Shapes:
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to treat
//     it as all ones
//   - djdb: (OutputSize) or (OutputSize, 1), output
func (Accelerator) BackpropDjdb(djda, dadz, djdb *array.AF32) error {
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	batchSize, outputSize := djda.Shape[0], djda.Shape[1]
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
	}
	if array.CheckShape("djdb", djdb, outputSize) != nil && array.CheckShape("djdb", djdb, outputSize, 1) != nil {
		return fmt.Errorf("djdb has shape %v, want [%d] or [%d 1]", djdb.Shape, outputSize, outputSize)
	}

	// Sum the rows of djda ⊙ dadz.  Walking row by row keeps every access
	// contiguous, so no transpose is needed.
	out := djdb.V[:outputSize]
	clear(out)
	for k := 0; k < batchSize; k++ {
		djdaRow := djda.V[k*outputSize : k*outputSize+outputSize]
		if dadz == nil {
			for i, v := range djdaRow {
				out[i] += v
			}
			continue
		}
		dadzRow := dadz.V[k*outputSize : k*outputSize+outputSize]
		for i, v := range djdaRow {
			out[i] += v * dadzRow[i]
		}
	}
	return nil
}

// BackpropDjdx computes the gradient of the loss with respect to a dense
// layer's input:
//
//	djdx[k, j] = sum_i djda[k, i] * dadz[k, i] * w[i, j]
//
// Shapes:
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to treat
//     it as all ones
//   - w: (OutputSize, InputSize), the layer weights
//   - djdx: (BatchSize, InputSize), output
func (Accelerator) BackpropDjdx(djda, dadz, w, djdx *array.AF32) error {
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	if err := array.CheckRank("w", w, 2); err != nil {
		return err
	}
	batchSize, outputSize := djda.Shape[0], djda.Shape[1]
	inputSize := w.Shape[1]
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
	}
	if err := array.CheckShape("w", w, outputSize, inputSize); err != nil {
		return err
	}
	if err := array.CheckShape("djdx", djdx, batchSize, inputSize); err != nil {
		return err
	}

	// Each djdx[k, j] is a dot product over the outputs, so transpose w to
	// make the output index the contiguous one.
	wTBuf := getScratch(inputSize * outputSize)
	defer putScratch(wTBuf)
	wT := *wTBuf
	transposeMul(wT, w.V, nil, outputSize, inputSize)

	// djdz = djda ⊙ dadz is the same for every column of a djdx row, so
	// compute it once per row rather than in the inner loop.
	var djdzRow []float32
	if dadz != nil {
		djdzRowBuf := getScratch(outputSize)
		defer putScratch(djdzRowBuf)
		djdzRow = *djdzRowBuf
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
			djdxRow[j] = denseDot2SIMD(gRow, wT[j*outputSize:j*outputSize+outputSize])
		}
	}
	return nil
}
