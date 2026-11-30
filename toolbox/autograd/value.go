package autograd

import (
	"math/rand"
	"slices"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

type OpType int

const (
	OpUnknown OpType = iota
	OpConcrete
	OpAdd
	OpDenseLayer
	OpReLU
)

type Value struct {
	ID int
	Op OpType

	// The inputs of this node.
	X []*Value

	// The output of this node, filled out during forward evaluation
	Y  *array.AF32
	YT *array.AF32 // Transpose, calculated during forward evaluation

	// Scratch value filled out during forward computation, to save the gradient
	// of the output with respect to each input.  Not used by all operation
	// types.
	DYDX []*array.AF32

	// Gradient of loss with respect to output, filled out during
	// backpropagation.
	DJDY  *array.AF32
	DJDYT *array.AF32 // Transpose, calculated during for efficiency

	// Trainable marks a parameter: a concrete value that an optimizer should
	// update using DJDY.  See Parameter.
	Trainable bool

	// Adam's first and second moment estimates for a trainable value, with
	// the same shape as Y.  Allocated by the first Adam.Step.
	AdamM, AdamV *array.AF32
}

func Concrete(y *array.AF32) *Value {
	v := &Value{
		Op:   OpConcrete,
		Y:    y,
		DJDY: array.AF32CopyShape(y),
	}

	// Transposes only make sense for matrices.
	if len(y.Shape) == 2 {
		v.YT = array.AF32CopyShape(y)
		array.AF32Transpose(y, v.YT)
		v.DJDYT = array.AF32CopyShape(y)
	}

	return v
}

// Parameter is like Concrete, but marks the value as trainable, so that
// optimizers such as Adam will update it.
func Parameter(y *array.AF32) *Value {
	v := Concrete(y)
	v.Trainable = true
	return v
}

func Add(a, b *Value) *Value {
	if !slices.Equal(a.Y.Shape, b.Y.Shape) {
		panic("a.Output.Shape != b.Output.Shape")
	}

	y := array.AF32CopyShape(a.Y)
	yT := array.AF32CopyShape(a.Y)
	array.AF32Transpose(a.Y, yT)

	return &Value{
		Op:   OpAdd,
		X:    []*Value{a, b},
		Y:    y,
		YT:   yT,
		DJDY: array.MakeAF32(a.Y.Shape...),
	}
}

// DenseLayer is a helper construct an OpDenseLayer node.  It has good
// initialization for weights.
//   - w (outputSize, inputSize)
//   - x (batchSize, inputSize)
//   - b (outputSize)
//
// Result has shape (batchSize, outputSize)
func DenseLayer(inputSize, outputSize int, x *Value, r *rand.Rand) (*Value /*v*/, *Value /*w*/, *Value /*b*/) {
	w := Parameter(array.MakeAF32(outputSize, inputSize))
	for i := 0; i < outputSize; i++ {
		for j := 0; j < inputSize; j++ {
			// Magical weight initialization copied from keras.
			w.Y.Set2(i, j, float32(r.NormFloat64())*0.1)
		}
	}

	b := Parameter(array.MakeAF32(outputSize))
	for i := 0; i < outputSize; i++ {
		b.Y.Set1(i, 0.1)
	}

	v := &Value{
		Op:    OpDenseLayer,
		X:     []*Value{w, x, b},
		Y:     array.MakeAF32(x.Y.Shape[0], w.Y.Shape[0]),
		YT:    array.MakeAF32(w.Y.Shape[0], x.Y.Shape[0]),
		DJDY:  array.MakeAF32(x.Y.Shape[0], w.Y.Shape[0]),
		DJDYT: array.MakeAF32(w.Y.Shape[0], x.Y.Shape[0]),
	}

	return v, w, b
}

func ReLUValue(x *Value) *Value {
	v := &Value{
		Op:   OpReLU,
		X:    []*Value{x},
		DYDX: []*array.AF32{array.MakeAF32(x.Y.Shape...)},
		Y:    array.MakeAF32(x.Y.Shape...),
		DJDY: array.MakeAF32(x.Y.Shape...),
	}
	if len(x.Y.Shape) == 2 {
		v.YT = array.MakeAF32(x.Y.Shape[1], x.Y.Shape[0])
	}
	return v
}

// TopologicalSort sorts the value DAG rooted at roots so that each node comes
// before all of its inputs, and each reachable node appears exactly once.  This
// is the correct order for backprop; reverse it for forward evaluation.
//
// It panics if the graph contains a cycle.
func TopologicalSort(roots []*Value) []*Value {
	const (
		unvisited = iota
		inProgress
		done
	)
	state := map[*Value]int{}

	// Depth-first postorder: a node is emitted only after all of its inputs
	// have been, giving an inputs-first order.
	var order []*Value
	var visit func(v *Value)
	visit = func(v *Value) {
		switch state[v] {
		case done:
			return
		case inProgress:
			panic("autograd: cycle in value graph")
		}
		state[v] = inProgress
		for _, inp := range v.X {
			visit(inp)
		}
		state[v] = done
		order = append(order, v)
	}
	for _, r := range roots {
		visit(r)
	}

	slices.Reverse(order)
	return order
}

// Number assigns each node reachable from roots a unique ID, starting at 1, in
// forward evaluation order.
func Number(roots []*Value) {
	order := TopologicalSort(roots)
	slices.Reverse(order)
	for i, v := range order {
		v.ID = i + 1
	}
}

func ForwardEvaluate(roots []*Value) {
	order := TopologicalSort(roots)
	slices.Reverse(order)

	for _, cur := range order {
		switch cur.Op {
		case OpConcrete:
			// Nothing to do --- the concrete value is already in output.

		case OpAdd:
			a := cur.X[0]
			b := cur.X[1]
			for i := 0; i < len(cur.Y.V); i++ {
				cur.Y.V[i] = a.Y.V[i] + b.Y.V[i]
			}

		case OpReLU:
			a := cur.X[0]
			for i := 0; i < len(cur.Y.V); i++ {
				if a.Y.V[i] >= 0 {
					cur.Y.V[i] = a.Y.V[i]
				} else {
					cur.Y.V[i] = 0
				}
			}
			if err := (simdops.Accelerator{}).ReLUActivationGradient(a.Y, cur.DYDX[0]); err != nil {
				panic(err)
			}

		case OpDenseLayer:
			w := cur.X[0]
			x := cur.X[1]
			b := cur.X[2]

			inputSize := x.Y.Shape[1]
			batchSize := cur.Y.Shape[0]
			outputSize := cur.Y.Shape[1]
			for k := 0; k < batchSize; k++ {
				for i := 0; i < outputSize; i++ {
					z := simdops.DenseDot2(
						w.Y.V[i*inputSize:i*inputSize+inputSize],
						x.Y.V[k*inputSize:k*inputSize+inputSize],
					)
					z += b.Y.At1(i)
					cur.Y.Set2(k, i, z)
				}
			}
		default:
			panic("unknown node.Op")
		}

		// Compute the transpose of the output, if a consumer needs it.
		if cur.YT != nil {
			array.AF32Transpose(cur.Y, cur.YT)
		}
	}
}

func Backpropagate(roots []*Value) {
	order := TopologicalSort(roots)

	// Gradients are accumulated into each node's DJDY, so clear out the values
	// from the previous pass.  The roots' DJDY was filled in by the caller.
	for _, cur := range order {
		if !slices.Contains(roots, cur) {
			clear(cur.DJDY.V)
		}
	}

	for _, cur := range order {
		// The nodes processed before us have filled up cur.DJDY with the full
		// gradient of the loss with respect to the output of this node.

		if cur.DJDYT != nil {
			array.AF32Transpose(cur.DJDY, cur.DJDYT)
		}

		switch cur.Op {
		case OpConcrete:
			// Nothing to do --- this node has no inputs, so GradientOfLossWRTOutput
			// is the correct gradient of the output with respect to the concrete
			// value.

		case OpAdd:
			a := cur.X[0]
			for i := 0; i < len(a.DJDY.V); i++ {
				a.DJDY.V[i] += cur.DJDY.V[i]
			}
			b := cur.X[1]
			for i := 0; i < len(b.DJDY.V); i++ {
				b.DJDY.V[i] += cur.DJDY.V[i]
			}

		case OpReLU:
			// Only one input: dj/dx = dj/dy * dy/dx
			for i := 0; i < len(cur.X[0].Y.V); i++ {
				cur.X[0].DJDY.V[i] += cur.DJDY.V[i] * cur.DYDX[0].V[i]
			}

		case OpDenseLayer:
			w := cur.X[0]
			x := cur.X[1]
			b := cur.X[2]

			inputSize := x.Y.Shape[1]
			batchSize := cur.Y.Shape[0]
			outputSize := cur.Y.Shape[1]

			// y = wx + b, dy/dw is x
			for i := 0; i < outputSize; i++ {
				for j := 0; j < inputSize; j++ {
					grad := simdops.DenseDot2(
						cur.DJDYT.V[i*batchSize:i*batchSize+batchSize],
						x.YT.V[j*batchSize:j*batchSize+batchSize],
					)
					w.DJDY.Set2(i, j, w.DJDY.At2(i, j)+grad)
				}
			}

			// y = wx + b, dy/db is 1.  b is broadcast across the batch, so sum
			// the gradient over the batch.
			for i := 0; i < outputSize; i++ {
				b.DJDY.V[i] += denseSum(cur.DJDYT.V[i*batchSize : i*batchSize+batchSize])
			}

			// y = wx + b, dy/dx is w
			for k := 0; k < batchSize; k++ {
				for j := 0; j < inputSize; j++ {
					grad := simdops.DenseDot2(
						cur.DJDY.V[k*outputSize:k*outputSize+outputSize],
						w.YT.V[j*outputSize:j*outputSize+outputSize],
					)
					x.DJDY.Set2(k, j, x.DJDY.At2(k, j)+grad)
				}
			}

		}

	}
}

func denseSum(v []float32) float32 {
	var sum float32
	for _, e := range v {
		sum += e
	}
	return sum
}
