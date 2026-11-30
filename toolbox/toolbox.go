package toolbox

import (
	"fmt"
	"math/rand"
	"slices"
	"time"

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

type Network struct {
	LossFunction LossFunctionType
	Layers       []*Layer
}

func (net *Network) LoadTensors(tensors map[string]*array.AF32) error {
	for l := 0; l < len(net.Layers); l++ {
		weightKey := fmt.Sprintf("net.%d.weights", l)
		weightTensor, ok := tensors[weightKey]
		if !ok {
			return fmt.Errorf("no entry for %s", weightKey)
		}
		wantWeightShape := []int{net.Layers[l].OutputSize, net.Layers[l].InputSize}
		if !slices.Equal(weightTensor.Shape, wantWeightShape) {
			return fmt.Errorf("wrong shape; got %v want %v", weightTensor.Shape, wantWeightShape)
		}
		net.Layers[l].W = weightTensor

		biasKey := fmt.Sprintf("net.%d.biases", l)
		biasTensor, ok := tensors[biasKey]
		if !ok {
			return fmt.Errorf("no entry for %s", biasKey)
		}
		// Biases are stored with shape (OutputSize).  Older checkpoints used
		// (OutputSize, 1), so accept that too and reshape it.
		outputSize := net.Layers[l].OutputSize
		if !slices.Equal(biasTensor.Shape, []int{outputSize}) && !slices.Equal(biasTensor.Shape, []int{outputSize, 1}) {
			return fmt.Errorf("%s has wrong shape; got %v want [%d] or [%d 1]", biasKey, biasTensor.Shape, outputSize, outputSize)
		}
		net.Layers[l].B = array.AF32Reshape(biasTensor, outputSize)
	}

	return nil
}

func (net *Network) DumpTensors(tensors map[string]*array.AF32) {
	for l := 0; l < len(net.Layers); l++ {
		tensors[fmt.Sprintf("net.%d.weights", l)] = net.Layers[l].W
		tensors[fmt.Sprintf("net.%d.biases", l)] = net.Layers[l].B
	}
}

// Apply runs the network forward on x, using acc for the heavy math.
//
// x is the input.  Shape (batchSize, layers[0].InputSize)
func (net *Network) Apply(acc Accelerator, x *array.AF32) (*array.AF32, error) {
	batchSize := x.Shape[0]

	// Collect max-sized layer output needed.
	maxOutputSize := x.Shape[1]
	for l := 0; l < len(net.Layers); l++ {
		if net.Layers[l].OutputSize > maxOutputSize {
			maxOutputSize = net.Layers[l].OutputSize
		}
	}

	// Make this in a weird way because we're going to keep resizing them as we
	// move forward through the layers.
	a0 := &array.AF32{
		V:     make([]float32, 0, batchSize*maxOutputSize),
		Shape: []int{0, 0},
	}
	z := &array.AF32{
		V:     make([]float32, 0, batchSize*maxOutputSize),
		Shape: []int{0, 0},
	}
	a1 := &array.AF32{
		V:     make([]float32, 0, batchSize*maxOutputSize),
		Shape: []int{0, 0},
	}

	// Copy the input into a0
	a0.V = a0.V[:batchSize*x.Shape[1]]
	a0.Shape[0] = batchSize
	a0.Shape[1] = x.Shape[1]
	copy(a0.V, x.V)

	for l := 0; l < len(net.Layers); l++ {
		// Resize our outputs correctly for this layer.
		z.V = z.V[:batchSize*net.Layers[l].OutputSize]
		z.Shape[0] = batchSize
		z.Shape[1] = net.Layers[l].OutputSize
		a1.V = a1.V[:batchSize*net.Layers[l].OutputSize]
		a1.Shape[0] = batchSize
		a1.Shape[1] = net.Layers[l].OutputSize

		// No need to save activation gradients.
		if err := net.Layers[l].Apply(acc, a0, a1, nil); err != nil {
			return nil, fmt.Errorf("while applying layer %d: %w", l, err)
		}

		// This layer's output becomes the input for the next layer.
		a0, a1 = a1, a0
	}

	return a0, nil
}

// xs is the input batches. Shape (batchSize, layers[0].InputSize)
// ys is the ground truth output batches.  Shape (batchSize, ?(dependent on loss function))
func (net *Network) Loss(ys, predictions *array.AF32, totalSamples int) float32 {
	switch net.LossFunction {
	case MeanSquaredError:
		return MeanSquaredErrorLoss(ys, predictions, totalSamples)
	case SparseCategoricalCrossEntropyFromLogits:
		return SparseCategoricalCrossEntropyLoss(ys, predictions, totalSamples)
	default:
		panic("unimplemented loss function type")
	}
}

type AdamEvaluationParameters struct {
	// acc performs the heavy math for each step.
	acc Accelerator

	step int

	// Adam parameters
	alpha, beta1, beta2, epsilon float32

	// Updated every step
	beta1T, beta2T float32

	batchSize int

	wTranspose []*array.AF32

	dadz, a, djda                            []*array.AF32
	dadzTranspose, aTranspose, djdaTranspose []*array.AF32

	// The current weight gradients per-layer
	djdw, djdb []*array.AF32

	// The first moment vectors for each layer
	oldMW []*array.AF32
	oldMB []*array.AF32
	newMW []*array.AF32
	newMB []*array.AF32

	// The second moment vectors for each layer
	oldVW []*array.AF32
	oldVB []*array.AF32
	newVW []*array.AF32
	newVB []*array.AF32

	Timings AdamEvaluationTimings
}

type AdamEvaluationTimings struct {
	Overall         time.Duration
	Forward         time.Duration
	Loss            time.Duration
	Backpropagation time.Duration
	MomentVectors   time.Duration
	WeightUpdate    time.Duration
}

func (t *AdamEvaluationTimings) Reset() {
	t.Overall = 0 * time.Second
	t.Forward = 0 * time.Second
	t.Loss = 0 * time.Second
	t.Backpropagation = 0 * time.Second
	t.MomentVectors = 0 * time.Second
	t.WeightUpdate = 0 * time.Second
}

func (aep *AdamEvaluationParameters) DumpTensors(tensors map[string]*array.AF32) {
	// This is garbage -- save scalars as {1} tensors
	tensors["adam.step"] = array.MakeScalarAF32(float32(aep.step))
	tensors["adam.alpha"] = array.MakeScalarAF32(aep.alpha)
	tensors["adam.beta1"] = array.MakeScalarAF32(aep.beta1)
	tensors["adam.beta2"] = array.MakeScalarAF32(aep.beta2)
	tensors["adam.epsilon"] = array.MakeScalarAF32(aep.epsilon)
	tensors["adam.beta1T"] = array.MakeScalarAF32(aep.beta1T)
	tensors["adam.beta2T"] = array.MakeScalarAF32(aep.beta2T)
	tensors["adam.batchSize"] = array.MakeScalarAF32(float32(aep.batchSize))

	// We don't save dadz, a, djda, djdw, djdb because they are scratch
	// variables overwritten at each step.

	// We don't save newMW, newVW, newMB, newVB because they are scratch
	// variables overwritten at each step.

	for l := 0; l < len(aep.oldMW); l++ {
		tensors[fmt.Sprintf("adam.%d.oldMW", l)] = aep.oldMW[l]
		tensors[fmt.Sprintf("adam.%d.oldVW", l)] = aep.oldVW[l]
		tensors[fmt.Sprintf("adam.%d.oldMB", l)] = aep.oldMB[l]
		tensors[fmt.Sprintf("adam.%d.oldVB", l)] = aep.oldVB[l]
	}
}

func loadIntFromTensor(tensors map[string]*array.AF32, key string) (int, error) {
	tensor, ok := tensors[key]
	if !ok {
		return 0, fmt.Errorf("missing tensor %s", key)
	}
	return int(tensor.At1(0)), nil
}

func loadFloat32FromTensor(tensors map[string]*array.AF32, key string) (float32, error) {
	tensor, ok := tensors[key]
	if !ok {
		return 0, fmt.Errorf("missing tensor %s", key)
	}

	return tensor.At1(0), nil
}

func (aep *AdamEvaluationParameters) LoadTensors(tensors map[string]*array.AF32) error {
	var err error
	aep.step, err = loadIntFromTensor(tensors, "adam.step")
	if err != nil {
		return err
	}
	aep.alpha, err = loadFloat32FromTensor(tensors, "adam.alpha")
	if err != nil {
		return err
	}
	aep.beta1, err = loadFloat32FromTensor(tensors, "adam.beta1")
	if err != nil {
		return err
	}
	aep.beta2, err = loadFloat32FromTensor(tensors, "adam.beta2")
	if err != nil {
		return err
	}
	aep.epsilon, err = loadFloat32FromTensor(tensors, "adam.epsilon")
	if err != nil {
		return err
	}
	aep.beta1T, err = loadFloat32FromTensor(tensors, "adam.beta1T")
	if err != nil {
		return err
	}
	aep.beta2T, err = loadFloat32FromTensor(tensors, "adam.beta2T")
	if err != nil {
		return err
	}
	aep.batchSize, err = loadIntFromTensor(tensors, "adam.batchSize")
	if err != nil {
		return err
	}

	for l := 0; l < len(aep.oldMW); l++ {
		var ok bool
		aep.oldMW[l], ok = tensors[fmt.Sprintf("adam.%d.oldMW", l)]
		if !ok {
			return fmt.Errorf("missing tensor adam.%d.oldMW", l)
		}
		aep.oldVW[l], ok = tensors[fmt.Sprintf("adam.%d.oldVW", l)]
		if !ok {
			return fmt.Errorf("missing tensor adam.%d.oldVW", l)
		}
		aep.oldMB[l], ok = tensors[fmt.Sprintf("adam.%d.oldMB", l)]
		if !ok {
			return fmt.Errorf("missing tensor adam.%d.oldMB", l)
		}
		aep.oldVB[l], ok = tensors[fmt.Sprintf("adam.%d.oldVB", l)]
		if !ok {
			return fmt.Errorf("missing tensor adam.%d.oldVB", l)
		}
	}

	return nil
}

// MakeAdamParameters prepares to train net with the Adam optimizer, using acc
// for the heavy math in each step.
func (net *Network) MakeAdamParameters(acc Accelerator, alpha float32, batchSize int) *AdamEvaluationParameters {
	aep := &AdamEvaluationParameters{
		acc: acc,

		alpha:   alpha,
		beta1:   0.9,
		beta2:   0.999,
		epsilon: 1e-7,

		beta1T: 0.9,
		beta2T: 0.999,

		batchSize: batchSize,
	}

	aep.wTranspose = make([]*array.AF32, len(net.Layers))
	aep.dadz = make([]*array.AF32, len(net.Layers))
	aep.dadzTranspose = make([]*array.AF32, len(net.Layers))
	aep.a = make([]*array.AF32, len(net.Layers))
	aep.aTranspose = make([]*array.AF32, len(net.Layers))
	aep.djda = make([]*array.AF32, len(net.Layers))
	aep.djdaTranspose = make([]*array.AF32, len(net.Layers))
	aep.djdw = make([]*array.AF32, len(net.Layers))
	aep.djdb = make([]*array.AF32, len(net.Layers))
	aep.oldMW = make([]*array.AF32, len(net.Layers))
	aep.oldVW = make([]*array.AF32, len(net.Layers))
	aep.oldMB = make([]*array.AF32, len(net.Layers))
	aep.oldVB = make([]*array.AF32, len(net.Layers))
	aep.newMW = make([]*array.AF32, len(net.Layers))
	aep.newVW = make([]*array.AF32, len(net.Layers))
	aep.newMB = make([]*array.AF32, len(net.Layers))
	aep.newVB = make([]*array.AF32, len(net.Layers))
	for l := 0; l < len(net.Layers); l++ {
		aep.wTranspose[l] = array.MakeAF32(net.Layers[l].InputSize, net.Layers[l].OutputSize)
		aep.dadz[l] = array.MakeAF32(batchSize, net.Layers[l].OutputSize)
		aep.dadzTranspose[l] = array.AF32CopyShape(aep.dadz[l])
		aep.a[l] = array.MakeAF32(batchSize, net.Layers[l].OutputSize)
		aep.aTranspose[l] = array.AF32CopyShape(aep.a[l])
		aep.djda[l] = array.MakeAF32(batchSize, net.Layers[l].OutputSize)
		aep.djdaTranspose[l] = array.AF32CopyShape(aep.djda[l])
		aep.djdw[l] = array.MakeAF32(net.Layers[l].OutputSize, net.Layers[l].InputSize)
		aep.djdb[l] = array.MakeAF32(net.Layers[l].OutputSize, 1)
		aep.oldMW[l] = array.MakeAF32(net.Layers[l].OutputSize, net.Layers[l].InputSize)
		aep.oldVW[l] = array.MakeAF32(net.Layers[l].OutputSize, net.Layers[l].InputSize)
		aep.oldMB[l] = array.MakeAF32(net.Layers[l].OutputSize, 1)
		aep.oldVB[l] = array.MakeAF32(net.Layers[l].OutputSize, 1)
		aep.newMW[l] = array.MakeAF32(net.Layers[l].OutputSize, net.Layers[l].InputSize)
		aep.newVW[l] = array.MakeAF32(net.Layers[l].OutputSize, net.Layers[l].InputSize)
		aep.newMB[l] = array.MakeAF32(net.Layers[l].OutputSize, 1)
		aep.newVB[l] = array.MakeAF32(net.Layers[l].OutputSize, 1)
	}

	return aep
}

// x is the input.  Shape (batchSize, layers[0].InputSize)
// y is the ground truth output.  Shape (batchSize, ?(dependent on loss function))
func (net *Network) Adam(acc Accelerator, x, y *array.AF32, alpha float32, steps int) error {
	batchSize := x.Shape[0]

	aep := net.MakeAdamParameters(acc, alpha, batchSize)

	for s := 0; s < steps; s++ {
		if err := net.AdamStep(x, y, aep); err != nil {
			return err
		}
	}
	return nil
}

func (net *Network) AdamStep(x, y *array.AF32, aep *AdamEvaluationParameters) error {
	start := time.Now()

	// Create transposed copies of djda, dadz, and a/x.  Backprop calculations of djdw
	// and djdb are better with k being the inner dimension.  Backprop
	// calculation of djdx is better with i as the inner dimension.
	xTranspose := array.AF32CopyShape(x)
	array.AF32Transpose(x, xTranspose)

	// Backprop of djdx wants the weights transposed.  Do this at the start of
	// each step (rather than after the weight update) so that it's correct on
	// the first step and after the weights are replaced, e.g. by loading a
	// checkpoint.
	for l := range net.Layers {
		array.AF32Transpose(net.Layers[l].W, aep.wTranspose[l])
	}

	forwardStart := time.Now()

	// Forward application, saving the activation gradients at each layer.
	for l := 0; l < len(net.Layers); l++ {
		in := x
		if l > 0 {
			in = aep.a[l-1]
		}
		if err := net.Layers[l].Apply(aep.acc, in, aep.a[l], aep.dadz[l]); err != nil {
			return fmt.Errorf("while applying layer %d: %w", l, err)
		}
		array.AF32Transpose(aep.a[l], aep.aTranspose[l])
		array.AF32Transpose(aep.dadz[l], aep.dadzTranspose[l])
	}

	aep.Timings.Forward += time.Since(forwardStart)

	lossStart := time.Now()

	switch net.LossFunction {
	case MeanSquaredError:
		MeanSquaredErrorLossGradient(y, aep.a[len(net.Layers)-1], aep.djda[len(net.Layers)-1])
	case SparseCategoricalCrossEntropyFromLogits:
		SparseCategoricalCrossEntropyLossGradient(y, aep.a[len(net.Layers)-1], aep.djda[len(net.Layers)-1])
	default:
		panic("unimplemented loss function type")
	}

	aep.Timings.Loss += time.Since(lossStart)

	backpropStart := time.Now()

	// Backprop.  djdx of layer l is the djda of layer l-1.
	for l := len(net.Layers) - 1; l >= 0; l-- {
		array.AF32Transpose(aep.djda[l], aep.djdaTranspose[l])

		inT := xTranspose
		if l > 0 {
			inT = aep.aTranspose[l-1]
		}
		if err := aep.acc.BackpropDjdw(inT, aep.djdaTranspose[l], aep.dadzTranspose[l], aep.djdw[l]); err != nil {
			return fmt.Errorf("while computing djdw for layer %d: %w", l, err)
		}
		if err := aep.acc.BackpropDjdb(aep.djdaTranspose[l], aep.dadzTranspose[l], aep.djdb[l]); err != nil {
			return fmt.Errorf("while computing djdb for layer %d: %w", l, err)
		}
		if l > 0 {
			if err := aep.acc.BackpropDjdx(aep.djda[l], aep.dadz[l], aep.wTranspose[l], aep.djda[l-1]); err != nil {
				return fmt.Errorf("while computing djdx for layer %d: %w", l, err)
			}
		}
	}

	aep.Timings.Backpropagation += time.Since(backpropStart)

	momentVectorsStart := time.Now()

	// Compute new Adam moment vectors
	beta1 := aep.beta1
	beta2 := aep.beta2
	for l := 0; l < len(net.Layers); l++ {
		for i := 0; i < net.Layers[l].OutputSize; i++ {
			for j := 0; j < net.Layers[l].InputSize; j++ {
				djdw := aep.djdw[l].At2(i, j)
				oldmw := aep.oldMW[l].At2(i, j)
				oldvw := aep.oldVW[l].At2(i, j)
				aep.newMW[l].Set2(i, j, beta1*oldmw+(1-beta1)*djdw)
				aep.newVW[l].Set2(i, j, beta2*oldvw+(1-beta2)*djdw*djdw)
			}
		}
	}

	for l := 0; l < len(net.Layers); l++ {
		for i := 0; i < net.Layers[l].OutputSize; i++ {
			djdb := aep.djdb[l].At2(i, 0)
			oldmb := aep.oldMB[l].At2(i, 0)
			oldvb := aep.oldVB[l].At2(i, 0)
			aep.newMB[l].Set1(i, beta1*oldmb+(1-beta1)*djdb)
			aep.newVB[l].Set1(i, beta2*oldvb+(1-beta2)*djdb*djdb)
		}
	}

	aep.Timings.MomentVectors += time.Since(momentVectorsStart)

	weightUpdateStart := time.Now()

	alpha := aep.alpha
	beta1T := aep.beta1T
	beta2T := aep.beta2T
	alphaT := alpha * math32.Sqrt(1-beta2T) / (1 - beta1T)

	for l := 0; l < len(net.Layers); l++ {
		for i := 0; i < net.Layers[l].OutputSize; i++ {
			for j := 0; j < net.Layers[l].InputSize; j++ {
				newW := net.Layers[l].W.At2(i, j) - alphaT*aep.newMW[l].At2(i, j)/(math32.Sqrt(aep.newVW[l].At2(i, j))+aep.epsilon)
				net.Layers[l].W.Set2(i, j, newW)
			}

			newB := net.Layers[l].B.At1(i) - alphaT*aep.newMB[l].At1(i)/(math32.Sqrt(aep.newVB[l].At1(i))+aep.epsilon)
			net.Layers[l].B.Set1(i, newB)
		}
	}

	aep.beta1T *= aep.beta1
	aep.beta2T *= aep.beta2

	aep.oldMW, aep.newMW = aep.newMW, aep.oldMW
	aep.oldMB, aep.newMB = aep.newMB, aep.oldMB
	aep.oldVW, aep.newVW = aep.newVW, aep.oldVW
	aep.oldVB, aep.newVB = aep.newVB, aep.oldVB

	aep.Timings.WeightUpdate += time.Since(weightUpdateStart)

	aep.Timings.Overall += time.Since(start)

	aep.step++
	return nil
}

type Layer struct {
	Activation ActivationType

	W *array.AF32 // Shape (OutputSize, InputSize)
	B *array.AF32 // Shape (OutputSize)

	InputSize  int
	OutputSize int
}

func MakeDense(activation ActivationType, inputSize, outputSize int, r *rand.Rand) *Layer {
	l := &Layer{
		Activation: activation,
		InputSize:  inputSize,
		OutputSize: outputSize,
		W:          array.MakeAF32(outputSize, inputSize),
		B:          array.MakeAF32(outputSize),
	}

	for i := 0; i < outputSize; i++ {
		for j := 0; j < inputSize; j++ {
			l.W.Set2(i, j, float32(r.NormFloat64())*0.1)
		}
		l.B.Set1(i, 0.1)
	}

	return l
}

// Apply the layer in the forward direction, using acc for the heavy math.
//
// x (input) is the layer input.  Shape (batchSize, lay.InputSize)
// a (output) is the layer's forward output.  Shape (batchSize, lay.OutputSize)
// dadz (output, optional) is the derivative of the activated output wrt the linear output.  Shape (batchSize, lay.OutputSize)
func (lay *Layer) Apply(acc Accelerator, x, a, dadz *array.AF32) error {
	if err := array.CheckShape("w", lay.W, lay.OutputSize, lay.InputSize); err != nil {
		return err
	}
	if err := array.CheckRank("a", a, 2); err != nil {
		return err
	}
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, a.Shape...); err != nil {
			return err
		}
	}

	// Write the linear activations into a.
	if err := acc.Dense(lay.W, x, lay.B, a); err != nil {
		return err
	}

	// Apply activation function to a elementwise.  Store activation gradients
	// in dadz if provided.
	switch lay.Activation {
	case ReLU:
		if dadz != nil {
			reluActivationGradient(a.V, dadz.V)
		}
		if err := acc.ReLUActivation(a); err != nil {
			return err
		}
	case Linear:
		if dadz != nil {
			linearActivationGradient(dadz.V)
		}
		// linear activation is a no-op
	case Sigmoid:
		if dadz != nil {
			sigmoidActivationGradient(a.V, dadz.V)
		}
		sigmoidActivation(a.V)
	default:
		return fmt.Errorf("unhandled activation function %v", lay.Activation)
	}

	return nil
}

// reluActivationGradient computes the derivative of the ReLU function.
//
// z (input) is the pre-activation linear output of a layer.
//
// dadz (output) is the derivative of ReLU(z)
func reluActivationGradient(z, dadz []float32) {
	if len(z) != len(dadz) {
		panic("len(z) != len(dadz)")
	}

	for i := 0; i < len(z); i++ {
		if z[i] <= 0 {
			dadz[i] = 0
		} else {
			dadz[i] = 1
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
