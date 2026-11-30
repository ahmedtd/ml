package toolbox

import (
	"fmt"
	"slices"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/chewxy/math32"
)

// Verify bounds check elimination with
//
//   go build -gcflags="-d=ssa/check_bce" ./toolbox/

type ActivationType int

const (
	ReLU ActivationType = iota
	Linear
	Sigmoid
)

type LossFunctionType int

const (
	SparseCategoricalCrossEntropyFromLogits LossFunctionType = iota
	MeanSquaredError
)

// y is the ground truth output.  Shape (batchSize, lay.OutputSize)
// a is the layer's forward output.  Shape (batchSize, lay.OutputSize)
// denom is the total number of samples we will calculate the loss over.  Useful for computing the loss over a set of batches.
func MeanSquaredErrorLoss(y, a *array.AF32, denom int) float32 {
	if len(y.Shape) != 2 {
		panic("len(y.Shape) != 2")
	}
	if len(a.Shape) != 2 {
		panic("len(a.Shape) != 2")
	}
	if !slices.Equal(y.Shape, a.Shape) {
		panic("y and a must have same shape")
	}

	batchSize := y.Shape[0]
	outputSize := y.Shape[1]

	loss := float32(0)

	for k := 0; k < batchSize; k++ {
		for i := 0; i < outputSize; i++ {
			diff := a.At2(k, i) - y.At2(k, i)
			loss += diff * diff / 2 / float32(denom) / float32(outputSize)
		}
	}

	return loss
}

// y is the ground truth output.  Shape (batchSize, lay.OutputSize)
// a is the layer's forward output.  Shape (batchSize, lay.OutputSize)
// dJda (output) is storage for the gradient of the loss wrt a.  Shape (batchSize, lay.OutputSize)
func MeanSquaredErrorLossGradient(y, a, dJda *array.AF32) {
	if len(y.Shape) != 2 {
		panic("len(y.Shape) != 2")
	}
	if !slices.Equal(y.Shape, a.Shape) {
		panic("y and a must have same shape")
	}
	if !slices.Equal(y.Shape, dJda.Shape) {
		panic("y and dJda must have same shape")
	}

	batchSize := a.Shape[0]
	outputSize := a.Shape[1]

	// Hints to help with bounds-check elimination
	_ = a.At2(batchSize-1, outputSize-1)
	_ = y.At2(batchSize-1, outputSize-1)
	_ = dJda.At2(batchSize-1, outputSize-1)

	for k := 0; k < batchSize; k++ {
		for i := 0; i < outputSize; i++ {
			grad := (a.At2(k, i) - y.At2(k, i)) / float32(batchSize) / float32(outputSize)
			dJda.Set2(k, i, grad)
		}
	}
}

// y is the ground truth output.  Shape (batchSize)
// a is the layer's forward output.  Shape (batchSize, lay.OutputSize)
func SparseCategoricalCrossEntropyLoss(y, a *array.AF32, denom int) float32 {
	if len(a.Shape) != 2 {
		panic("len(a.Shape) != 2")
	}
	batchSize := a.Shape[0]
	outputSize := a.Shape[1]

	if !slices.Equal(y.Shape, []int{batchSize}) {
		panic("y.Shape != {batchSize}")
	}

	loss := float32(0)
	for k := 0; k < batchSize; k++ {
		// Inlined logSumExp over l
		maxa := math32.Inf(-1)
		for l := 0; l < outputSize; l++ {
			if a.At2(k, l) > maxa {
				maxa = a.At2(k, l)
			}
		}
		var suma float32
		for l := 0; l < outputSize; l++ {
			suma += math32.Exp(a.At2(k, l) - maxa)
		}

		for i := 0; i < outputSize; i++ {
			if y.At1(k) == float32(i) {
				softmax := math32.Exp(a.At2(k, i)-maxa) / suma

				// Clamp softmax to make sure the loss is finite.
				//
				// https://stackoverflow.com/a/70608107
				if softmax < 1e-7 {
					softmax = 1e-7
				}
				if softmax > 1-1e-7 {
					softmax = 1 - 1e-7
				}

				loss += -math32.Log(softmax) / float32(denom)
			}
		}
	}

	return loss
}

// y is the ground truth output.  Shape (batchSize)
// a is the layer's forward output.  Shape (batchSize, lay.OutputSize)
// dJda (scratch) is storage for the gradient of the loss wrt a.  Shape (batchSize, lay.OutputSize)
func SparseCategoricalCrossEntropyLossGradient(y, a, dJda *array.AF32) {
	if len(a.Shape) != 2 {
		panic("len(a.Shape) != 2")
	}
	batchSize := a.Shape[0]
	outputSize := a.Shape[1]

	if !slices.Equal(y.Shape, []int{batchSize}) {
		panic("y.Shape != {batchSize}")
	}
	if !slices.Equal(dJda.Shape, []int{batchSize, outputSize}) {
		panic("dJda.Shape != {batchSize, outputSize}")
	}

	// Hints for bounds-check elimination.
	_ = a.At2(batchSize-1, outputSize-1)
	_ = y.At1(batchSize - 1)
	_ = dJda.At2(batchSize-1, outputSize-1)

	// ref https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/

	for k := 0; k < batchSize; k++ {
		// We are taking softmax(a[k, l]) for all l.
		//
		// For stability, use the identity softmax(v) = softmax(v - c), and
		// subtract the maximimum element of a from every element as we evaluate
		// the softmax.
		//
		// https://stackoverflow.com/questions/42599498/numerically-stable-softmax

		maxa := math32.Inf(-1)
		for l := 0; l < outputSize; l++ {
			if a.At2(k, l) > maxa {
				maxa = a.At2(k, l)
			}
		}

		var sum float32
		for l := 0; l < outputSize; l++ {
			sum += math32.Exp(a.At2(k, l) - maxa)
		}

		for i := 0; i < outputSize; i++ {
			softmax := math32.Exp(a.At2(k, i)-maxa) / sum

			// Clamp softmax to make sure the loss is finite.
			//
			// https://stackoverflow.com/a/70608107
			if softmax < 1e-7 {
				softmax = 1e-7
			}
			if softmax > 1-1e-7 {
				softmax = 1 - 1e-7
			}

			if y.At1(k) == float32(i) {
				dJda.Set2(k, i, (softmax-1)/float32(batchSize))
			} else {
				dJda.Set2(k, i, (softmax-0)/float32(batchSize))
			}
		}
	}
}

func linearActivationGradient(dadz []float32) {
	for i := 0; i < len(dadz); i++ {
		dadz[i] = 1
	}
}

func sigmoidActivation(z []float32) {
	for i := 0; i < len(z); i++ {
		z[i] = 1 / (1 + math32.Exp(-z[i]))
	}
}

func sigmoidActivationGradient(z, dadz []float32) {
	for i := 0; i < len(z); i++ {
		tmp := math32.Exp(-z[i])
		dadz[i] = -tmp / (1 + tmp) / (1 + tmp)
	}
}

// im2col unrolls the memory accesses that need to be performed by a convolution
// over an image, so that the inner loop of the convolution kernel application
// is a sequential access pattern with no cache misses.
//
// For example, turns a {25,25} tensor into
func im2col(kernelSize, stride int, in, out *array.AF32) {
	if len(in.Shape) != 2 {
		panic("len(in.Shape) != 2")
	}
	wantOutShape := []int{in.Shape[0] / stride, in.Shape[1] / stride, kernelSize * kernelSize}
	if !slices.Equal(out.Shape, wantOutShape) {
		panic(fmt.Sprintf("out.Shape != %v", wantOutShape))
	}

	for i := 0; i < in.Shape[0]; i += stride {
		for j := 0; j < in.Shape[1]; j += stride {
			for k := 0; k < kernelSize; k++ {
				for l := 0; l < kernelSize; l++ {
					r := i - kernelSize/2 + k
					c := j - kernelSize/2 + l
					if r < 0 || c < 0 || r >= in.Shape[0] || r >= in.Shape[1] {
						out.Set3(i, j, k*kernelSize+l, 0)
					} else {
						out.Set3(i, j, k*kernelSize+l, in.At2(i-kernelSize/2+k, j-kernelSize/2+l))
					}
				}
			}
		}
	}
}
