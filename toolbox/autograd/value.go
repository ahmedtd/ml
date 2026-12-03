package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
)

type OpType int

const (
	OpUnknown OpType = iota
	OpConcrete
	OpAdd
	OpDenseLayer
	OpReLU
	OpConv2D
	OpReshape
)

type Value struct {
	ID int
	Op OpType

	// The inputs of this node.
	X []*Value

	// The output of this node, filled out during forward evaluation
	Y *array.AF32

	// Scratch value filled out during forward computation, to save the gradient
	// of the output with respect to each input.  Not used by all operation
	// types.
	DYDX []*array.AF32

	// Gradient of loss with respect to output, filled out during
	// backpropagation.
	DJDY *array.AF32

	// Scratch space for this node's contribution to the gradient of the loss
	// with respect to each input, filled out during backpropagation.  The
	// accelerator writes it here, and it is then added into the input's DJDY
	// (an input may feed several nodes, so contributions must be summed).
	// Not used by all operation types.
	DJDX []*array.AF32

	// Conv holds the stride and padding of an OpConv2D node.
	Conv conv.Params

	// Trainable marks a parameter: a concrete value that an optimizer should
	// update using DJDY.  See Parameter.
	Trainable bool

	// RequiresGrad asks Backpropagate to compute DJDY for this node even if it
	// isn't Trainable and doesn't depend on anything Trainable (for example,
	// to get the gradient of the loss with respect to the graph's input).
	RequiresGrad bool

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

	return &Value{
		Op:   OpAdd,
		X:    []*Value{a, b},
		Y:    array.AF32CopyShape(a.Y),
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

	batchSize := x.Y.Shape[0]
	v := &Value{
		Op:   OpDenseLayer,
		X:    []*Value{w, x, b},
		Y:    array.MakeAF32(batchSize, outputSize),
		DJDY: array.MakeAF32(batchSize, outputSize),
		DJDX: []*array.AF32{
			array.AF32CopyShape(w.Y),
			array.AF32CopyShape(x.Y),
			array.AF32CopyShape(b.Y),
		},
	}

	return v, w, b
}

// Conv2DLayer constructs an OpConv2D node, a 2D convolution plus bias, with
// He-initialized weights.  See package conv for the layouts.
//   - x (N, H, W, Cin)
//   - w (outChannels, kh, kw, Cin)
//   - b (outChannels)
//
// Result has shape (N, OH, OW, outChannels); see conv.Params.OutputSize.  It
// panics if the shapes and params are inconsistent.
func Conv2DLayer(x *Value, kh, kw, outChannels int, p conv.Params, r *rand.Rand) (*Value /*v*/, *Value /*w*/, *Value /*b*/) {
	if len(x.Y.Shape) != 4 {
		panic(fmt.Sprintf("Conv2DLayer input must be rank 4 (N, H, W, C), got shape %v", x.Y.Shape))
	}
	cin := x.Y.Shape[3]

	// He initialization, suited to a following ReLU.
	w := Parameter(array.MakeAF32(outChannels, kh, kw, cin))
	std := math.Sqrt(2 / float64(kh*kw*cin))
	for i := range w.Y.V {
		w.Y.V[i] = float32(r.NormFloat64() * std)
	}
	b := Parameter(array.MakeAF32(outChannels))

	g, err := conv.NewGeometry("x", x.Y, "w", w.Y, p)
	if err != nil {
		panic(fmt.Sprintf("Conv2DLayer: %v", err))
	}
	v := &Value{
		Op:   OpConv2D,
		X:    []*Value{w, x, b},
		Conv: p,
		Y:    array.MakeAF32(g.OutputShape()...),
		DJDY: array.MakeAF32(g.OutputShape()...),
		DJDX: []*array.AF32{
			array.AF32CopyShape(w.Y),
			array.AF32CopyShape(x.Y),
			array.AF32CopyShape(b.Y),
		},
	}
	return v, w, b
}

// Reshape constructs an OpReshape node, whose output has the same elements as
// x in the same order, with a new shape.  For example, Reshape(x, n, h*w*c)
// flattens a (n, h, w, c) convolution output for a dense layer.
func Reshape(x *Value, shape ...int) *Value {
	// The output gets its own storage rather than aliasing x's, so that
	// Backpropagate can clear and accumulate each node's DJDY independently.
	y := array.AF32Reshape(array.AF32CopyShape(x.Y), shape...)
	return &Value{
		Op:   OpReshape,
		X:    []*Value{x},
		Y:    y,
		DJDY: array.AF32CopyShape(y),
	}
}

func ReLUValue(x *Value) *Value {
	return &Value{
		Op:   OpReLU,
		X:    []*Value{x},
		DYDX: []*array.AF32{array.MakeAF32(x.Y.Shape...)},
		Y:    array.MakeAF32(x.Y.Shape...),
		DJDY: array.MakeAF32(x.Y.Shape...),
	}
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

		case OpConv2D:
			w := cur.X[0]
			x := cur.X[1]
			b := cur.X[2]
			if err := acc.Conv2D(w.Y, x.Y, b.Y, cur.Y, cur.Conv); err != nil {
				return fmt.Errorf("while computing conv2d layer: %w", err)
			}

		case OpReshape:
			copy(cur.Y.V, cur.X[0].Y.V)

		default:
			return fmt.Errorf("unknown op %v", cur.Op)
		}
	}

	return nil
}

// Backpropagate computes DJDY for the nodes reachable from roots that need
// it, using acc for the tensor operations.  The caller must have filled in
// each root's DJDY with the gradient of the loss with respect to that root,
// and run ForwardEvaluate.
//
// A node needs its gradient if it is Trainable, has RequiresGrad set, or has
// an input that needs its gradient.  Other nodes' DJDY is left untouched.  In
// particular, the gradient with respect to a Concrete input is skipped unless
// requested, which saves a large matmul at the first layer of a network.
func Backpropagate(acc toolbox.Accelerator, roots []*Value) error {
	order := TopologicalSort(roots)

	// order has consumers before inputs, so walk it backward to see each
	// node's inputs first.
	needsGrad := make(map[*Value]bool, len(order))
	for i := len(order) - 1; i >= 0; i-- {
		cur := order[i]
		needs := cur.Trainable || cur.RequiresGrad
		for _, inp := range cur.X {
			needs = needs || needsGrad[inp]
		}
		needsGrad[cur] = needs
	}

	// Gradients are accumulated into each node's DJDY, so clear out the values
	// from the previous pass.  The roots' DJDY was filled in by the caller.
	for _, cur := range order {
		if needsGrad[cur] && !slices.Contains(roots, cur) {
			clear(cur.DJDY.V)
		}
	}

	for _, cur := range order {
		if !needsGrad[cur] {
			continue
		}

		// The nodes processed before us have filled up cur.DJDY with the full
		// gradient of the loss with respect to the output of this node.

		switch cur.Op {
		case OpConcrete:
			// Nothing to do --- this node has no inputs, so GradientOfLossWRTOutput
			// is the correct gradient of the output with respect to the concrete
			// value.

		case OpAdd:
			for _, inp := range cur.X {
				if needsGrad[inp] {
					addInto(inp.DJDY, cur.DJDY)
				}
			}

		case OpReLU:
			// Only one input: dj/dx = dj/dy * dy/dx
			if x := cur.X[0]; needsGrad[x] {
				for i := 0; i < len(x.Y.V); i++ {
					x.DJDY.V[i] += cur.DJDY.V[i] * cur.DYDX[0].V[i]
				}
			}

		case OpDenseLayer:
			// y = x * transpose(w) + b
			w := cur.X[0]
			x := cur.X[1]
			b := cur.X[2]
			djdw, djdx, djdb := cur.DJDX[0], cur.DJDX[1], cur.DJDX[2]

			// There's no activation function folded into this node, so pass
			// a nil activation gradient, which the accelerator treats as all
			// ones.

			if needsGrad[w] {
				if err := acc.BackpropDjdw(x.Y, cur.DJDY, nil, djdw); err != nil {
					return fmt.Errorf("while computing dense layer weight gradient: %w", err)
				}
				addInto(w.DJDY, djdw)
			}
			if needsGrad[b] {
				if err := acc.BackpropDjdb(cur.DJDY, nil, djdb); err != nil {
					return fmt.Errorf("while computing dense layer bias gradient: %w", err)
				}
				addInto(b.DJDY, djdb)
			}
			if needsGrad[x] {
				if err := acc.BackpropDjdx(cur.DJDY, nil, w.Y, djdx); err != nil {
					return fmt.Errorf("while computing dense layer input gradient: %w", err)
				}
				addInto(x.DJDY, djdx)
			}

		case OpConv2D:
			w := cur.X[0]
			x := cur.X[1]
			b := cur.X[2]
			djdw, djdx, djdb := cur.DJDX[0], cur.DJDX[1], cur.DJDX[2]

			if needsGrad[w] {
				if err := acc.Conv2DBackpropDjdw(x.Y, cur.DJDY, djdw, cur.Conv); err != nil {
					return fmt.Errorf("while computing conv2d weight gradient: %w", err)
				}
				addInto(w.DJDY, djdw)
			}
			if needsGrad[b] {
				// The bias is added at every output pixel, so its gradient
				// is the column sum of djdy viewed as (N*OH*OW, Cout).
				cout := cur.DJDY.Shape[3]
				djdy2 := array.AF32Reshape(cur.DJDY, len(cur.DJDY.V)/cout, cout)
				if err := acc.BackpropDjdb(djdy2, nil, djdb); err != nil {
					return fmt.Errorf("while computing conv2d bias gradient: %w", err)
				}
				addInto(b.DJDY, djdb)
			}
			if needsGrad[x] {
				if err := acc.Conv2DBackpropDjdx(cur.DJDY, w.Y, djdx, cur.Conv); err != nil {
					return fmt.Errorf("while computing conv2d input gradient: %w", err)
				}
				addInto(x.DJDY, djdx)
			}

		case OpReshape:
			if x := cur.X[0]; needsGrad[x] {
				addInto(x.DJDY, cur.DJDY)
			}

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
