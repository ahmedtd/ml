package autograd

import (
	"fmt"
	"math/rand"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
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

	// Scratch space for this node's contribution to the gradient of the loss
	// with respect to each input, filled out during backpropagation.  The
	// accelerator writes it here, and it is then added into the input's DJDY
	// (an input may feed several nodes, so contributions must be summed).
	// Not used by all operation types.
	DJDX []*array.AF32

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

	// Backprop needs the transpose of the input.
	if x.YT == nil {
		x.YT = array.MakeAF32(x.Y.Shape[1], x.Y.Shape[0])
	}

	v := &Value{
		Op:    OpDenseLayer,
		X:     []*Value{w, x, b},
		Y:     array.MakeAF32(x.Y.Shape[0], w.Y.Shape[0]),
		YT:    array.MakeAF32(w.Y.Shape[0], x.Y.Shape[0]),
		DJDY:  array.MakeAF32(x.Y.Shape[0], w.Y.Shape[0]),
		DJDYT: array.MakeAF32(w.Y.Shape[0], x.Y.Shape[0]),
		DJDX: []*array.AF32{
			array.AF32CopyShape(w.Y),
			array.AF32CopyShape(x.Y),
			array.AF32CopyShape(b.Y),
		},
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

// ForwardEvaluate computes Y for every node reachable from roots, using acc
// for the tensor operations.
func ForwardEvaluate(acc toolbox.Accelerator, roots []*Value) error {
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
			if err := acc.ReLUActivationGradient(a.Y, cur.DYDX[0]); err != nil {
				return fmt.Errorf("while computing ReLU gradient: %w", err)
			}
			copy(cur.Y.V, a.Y.V)
			if err := acc.ReLUActivation(cur.Y); err != nil {
				return fmt.Errorf("while computing ReLU: %w", err)
			}

		case OpDenseLayer:
			w := cur.X[0]
			x := cur.X[1]
			b := cur.X[2]
			if err := acc.Dense(w.Y, x.Y, b.Y, cur.Y); err != nil {
				return fmt.Errorf("while computing dense layer: %w", err)
			}

		default:
			return fmt.Errorf("unknown op %v", cur.Op)
		}

		// Compute the transpose of the output, if a consumer needs it.
		if cur.YT != nil {
			array.AF32Transpose(cur.Y, cur.YT)
		}
	}

	return nil
}

// Backpropagate computes DJDY for every node reachable from roots, using acc
// for the tensor operations.  The caller must have filled in each root's DJDY
// with the gradient of the loss with respect to that root, and run
// ForwardEvaluate.
func Backpropagate(acc toolbox.Accelerator, roots []*Value) error {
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
			// y = x * transpose(w) + b
			w := cur.X[0]
			x := cur.X[1]
			b := cur.X[2]
			djdw, djdx, djdb := cur.DJDX[0], cur.DJDX[1], cur.DJDX[2]

			// There's no activation function folded into this node, so pass
			// a nil activation gradient.
			if err := acc.BackpropDjdw(x.YT, cur.DJDYT, nil, djdw); err != nil {
				return fmt.Errorf("while computing dense layer weight gradient: %w", err)
			}
			if err := acc.BackpropDjdb(cur.DJDYT, nil, djdb); err != nil {
				return fmt.Errorf("while computing dense layer bias gradient: %w", err)
			}
			if err := acc.BackpropDjdx(cur.DJDY, nil, w.YT, djdx); err != nil {
				return fmt.Errorf("while computing dense layer input gradient: %w", err)
			}

			addInto(w.DJDY, djdw)
			addInto(x.DJDY, djdx)
			addInto(b.DJDY, djdb)

		default:
			return fmt.Errorf("unknown op %v", cur.Op)
		}
	}

	return nil
}

// addInto computes dst += src elementwise.
func addInto(dst, src *array.AF32) {
	d := dst.V[:len(src.V)]
	for i, v := range src.V {
		d[i] += v
	}
}
