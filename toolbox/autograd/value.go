package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/tensor"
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
	OpEmbedding
)

// Value is a node in a computation graph.
//
// Building a graph only records shapes and initial values; nothing touches an
// accelerator.  The node's tensors are allocated on an accelerator by
// Allocate, which ForwardEvaluate and Backpropagate call as needed, and stay
// there: use Set and Get, or the accelerator directly, to move data in and
// out.
type Value struct {
	ID int
	Op OpType

	// The inputs of this node.
	X []*Value

	// Shape is the shape of the node's output.
	Shape []int

	// Init, if non-nil, is uploaded into Y when the node is allocated.  It
	// holds the initial value of a Concrete or Parameter.
	Init *array.AF32

	// Conv holds the stride and padding of an OpConv2D node.
	Conv conv.Params

	// Trainable marks a parameter: a concrete value that an optimizer should
	// update using DJDY.  See Parameter.
	Trainable bool

	// RequiresGrad asks Backpropagate to compute DJDY for this node even if it
	// isn't Trainable and doesn't depend on anything Trainable (for example,
	// to get the gradient of the loss with respect to the graph's input).
	RequiresGrad bool

	// acc is the accelerator the tensors below were allocated on, or nil.
	acc toolbox.Accelerator

	// The output of this node, filled out during forward evaluation.
	Y toolbox.Tensor

	// Gradient of loss with respect to output, filled out during
	// backpropagation.
	DJDY toolbox.Tensor

	// Adam's first and second moment estimates for a trainable value, with
	// the same shape as Y.  Allocated by the first Adam.Step.
	AdamM, AdamV toolbox.Tensor
}

// Concrete makes a leaf node whose value is y (which is uploaded when the
// node is allocated, and may be replaced later with Set).
func Concrete(y *array.AF32) *Value {
	return &Value{
		Op:    OpConcrete,
		Shape: slices.Clone(y.Shape),
		Init:  y,
	}
}

// Parameter is like Concrete, but marks the value as trainable, so that
// optimizers such as Adam will update it.
func Parameter(y *array.AF32) *Value {
	v := Concrete(y)
	v.Trainable = true
	return v
}

func Add(a, b *Value) *Value {
	if !slices.Equal(a.Shape, b.Shape) {
		panic(fmt.Sprintf("Add: shapes %v and %v differ", a.Shape, b.Shape))
	}
	return &Value{
		Op:    OpAdd,
		X:     []*Value{a, b},
		Shape: slices.Clone(a.Shape),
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
	if len(x.Shape) != 2 || x.Shape[1] != inputSize {
		panic(fmt.Sprintf("DenseLayer input has shape %v, want (batchSize, %d)", x.Shape, inputSize))
	}

	wInit := array.MakeAF32(outputSize, inputSize)
	for i := range wInit.V {
		// Magical weight initialization copied from keras.
		wInit.V[i] = float32(r.NormFloat64()) * 0.1
	}
	w := Parameter(wInit)

	bInit := array.MakeAF32(outputSize)
	for i := range bInit.V {
		bInit.V[i] = 0.1
	}
	b := Parameter(bInit)

	v := &Value{
		Op:    OpDenseLayer,
		X:     []*Value{w, x, b},
		Shape: []int{x.Shape[0], outputSize},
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
	if len(x.Shape) != 4 {
		panic(fmt.Sprintf("Conv2DLayer input must be rank 4 (N, H, W, C), got shape %v", x.Shape))
	}
	cin := x.Shape[3]

	// He initialization, suited to a following ReLU.
	wInit := array.MakeAF32(outChannels, kh, kw, cin)
	std := math.Sqrt(2 / float64(kh*kw*cin))
	for i := range wInit.V {
		wInit.V[i] = float32(r.NormFloat64() * std)
	}
	w := Parameter(wInit)
	b := Parameter(array.MakeAF32(outChannels))

	g, err := conv.NewGeometry("x", x.Shape, "w", wInit.Shape, p)
	if err != nil {
		panic(fmt.Sprintf("Conv2DLayer: %v", err))
	}
	v := &Value{
		Op:    OpConv2D,
		X:     []*Value{w, x, b},
		Conv:  p,
		Shape: g.OutputShape(),
	}
	return v, w, b
}

// Embedding constructs an OpEmbedding node that looks up a vector for each
// token ID, with a new trainable table of N(0, 1)-initialized embeddings (as
// in torch.nn.Embedding).
//   - ids: any shape; float32s holding integer token IDs in [0, vocabSize)
//   - w (vocabSize, dim), the table
//
// Result has shape ids.Shape ++ (dim).  A token with an invalid ID gets a
// vector of zeros; see toolbox.Accelerator.Embedding.  ids gets no gradient.
func Embedding(ids *Value, vocabSize, dim int, r *rand.Rand) (*Value /*v*/, *Value /*w*/) {
	wInit := array.MakeAF32(vocabSize, dim)
	for i := range wInit.V {
		wInit.V[i] = float32(r.NormFloat64())
	}
	w := Parameter(wInit)
	return EmbeddingFrom(ids, w), w
}

// EmbeddingFrom is like Embedding, but looks up vectors in an existing table
// w (vocabSize, dim): for example, pretrained weights, or a table shared
// with another layer.
func EmbeddingFrom(ids, w *Value) *Value {
	if len(w.Shape) != 2 {
		panic(fmt.Sprintf("EmbeddingFrom: table must be rank 2 (vocabSize, dim), got shape %v", w.Shape))
	}
	return &Value{
		Op:    OpEmbedding,
		X:     []*Value{w, ids},
		Shape: append(slices.Clone(ids.Shape), w.Shape[1]),
	}
}

// Reshape constructs an OpReshape node, whose output has the same elements as
// x in the same order, with a new shape.  For example, Reshape(x, n, h*w*c)
// flattens a (n, h, w, c) convolution output for a dense layer.
func Reshape(x *Value, shape ...int) *Value {
	if tensor.Size(shape) != tensor.Size(x.Shape) {
		panic(fmt.Sprintf("Reshape: can't reshape %v to %v", x.Shape, shape))
	}
	// The output gets its own storage rather than aliasing x's, so that
	// Backpropagate can clear and accumulate each node's DJDY independently.
	return &Value{
		Op:    OpReshape,
		X:     []*Value{x},
		Shape: slices.Clone(shape),
	}
}

func ReLUValue(x *Value) *Value {
	return &Value{
		Op:    OpReLU,
		X:     []*Value{x},
		Shape: slices.Clone(x.Shape),
	}
}

// Allocate allocates Y and DJDY on acc for every node reachable from roots
// that doesn't have them yet, uploading each node's Init.  It is an error for
// a node to already be allocated on a different accelerator.
func Allocate(acc toolbox.Accelerator, roots []*Value) error {
	for _, v := range TopologicalSort(roots) {
		if v.acc == acc {
			continue
		}
		if v.acc != nil {
			return fmt.Errorf("value %d is allocated on a different accelerator", v.ID)
		}
		y, err := acc.Alloc(v.Shape...)
		if err != nil {
			return fmt.Errorf("while allocating value %d: %w", v.ID, err)
		}
		djdy, err := acc.Alloc(v.Shape...)
		if err != nil {
			acc.Free(y)
			return fmt.Errorf("while allocating gradient of value %d: %w", v.ID, err)
		}
		if v.Init != nil {
			if err := acc.Upload(y, v.Init); err != nil {
				acc.Free(y)
				acc.Free(djdy)
				return fmt.Errorf("while uploading value %d: %w", v.ID, err)
			}
		}
		v.acc, v.Y, v.DJDY = acc, y, djdy
	}
	return nil
}

// Free releases the accelerator tensors of every node reachable from roots,
// so that the graph may be allocated again (on the same or another
// accelerator).  Each node's Init is kept, but not updated: a trained
// parameter's value is lost unless it was downloaded first.
func Free(roots []*Value) {
	for _, v := range TopologicalSort(roots) {
		if v.acc == nil {
			continue
		}
		for _, t := range []toolbox.Tensor{v.Y, v.DJDY, v.AdamM, v.AdamV} {
			if t != nil {
				v.acc.Free(t)
			}
		}
		v.acc, v.Y, v.DJDY, v.AdamM, v.AdamV = nil, nil, nil, nil, nil
	}
}

// Set uploads a into the node's value, allocating the node on acc if needed.
// It is typically used to feed a new batch into a Concrete input.
func (v *Value) Set(acc toolbox.Accelerator, a *array.AF32) error {
	if err := Allocate(acc, []*Value{v}); err != nil {
		return err
	}
	return acc.Upload(v.Y, a)
}

// Get downloads the node's value into dst, waiting for any queued
// operations that compute it.
func (v *Value) Get(dst *array.AF32) error {
	if v.acc == nil {
		return fmt.Errorf("value %d is not allocated", v.ID)
	}
	return v.acc.Download(dst, v.Y)
}

// GetGrad downloads the node's gradient (DJDY) into dst.
func (v *Value) GetGrad(dst *array.AF32) error {
	if v.acc == nil {
		return fmt.Errorf("value %d is not allocated", v.ID)
	}
	return v.acc.Download(dst, v.DJDY)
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
// for the tensor operations, allocating the graph on acc first if needed.
// The operations may run asynchronously; see toolbox.Accelerator.
func ForwardEvaluate(acc toolbox.Accelerator, roots []*Value) error {
	if err := Allocate(acc, roots); err != nil {
		return err
	}
	order := TopologicalSort(roots)
	slices.Reverse(order)

	for _, cur := range order {
		var err error
		switch cur.Op {
		case OpConcrete:
			// Nothing to do --- the concrete value is already in Y.

		case OpAdd:
			err = acc.Add(cur.X[0].Y, cur.X[1].Y, cur.Y)

		case OpReLU:
			err = acc.ReLU(cur.X[0].Y, cur.Y)

		case OpDenseLayer:
			w, x, b := cur.X[0], cur.X[1], cur.X[2]
			err = acc.Dense(w.Y, x.Y, b.Y, cur.Y)

		case OpConv2D:
			w, x, b := cur.X[0], cur.X[1], cur.X[2]
			err = acc.Conv2D(w.Y, x.Y, b.Y, cur.Y, cur.Conv)

		case OpReshape:
			err = acc.Copy(cur.Y, cur.X[0].Y)

		case OpEmbedding:
			w, ids := cur.X[0], cur.X[1]
			err = acc.Embedding(w.Y, ids.Y, cur.Y)

		default:
			err = fmt.Errorf("unknown op %v", cur.Op)
		}
		if err != nil {
			return fmt.Errorf("while evaluating value %d (op %v): %w", cur.ID, cur.Op, err)
		}
	}

	return nil
}

// Backpropagate computes DJDY for the nodes reachable from roots that need
// it, using acc for the tensor operations.  The caller must have filled in
// each root's DJDY with the gradient of the loss with respect to that root
// (for example with acc.SparseCategoricalCrossEntropyLossGradient), and run
// ForwardEvaluate.
//
// A node needs its gradient if it is Trainable, has RequiresGrad set, or has
// an input that needs its gradient.  Other nodes' DJDY is left untouched.  In
// particular, the gradient with respect to a Concrete input is skipped unless
// requested, which saves a large matmul at the first layer of a network.
func Backpropagate(acc toolbox.Accelerator, roots []*Value) error {
	if err := Allocate(acc, roots); err != nil {
		return err
	}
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

	// The accelerator's gradient operations add into each input's DJDY (an
	// input may feed several nodes), so clear out the values from the
	// previous pass.  The roots' DJDY was filled in by the caller.
	for _, cur := range order {
		if needsGrad[cur] && !slices.Contains(roots, cur) {
			if err := acc.Zero(cur.DJDY); err != nil {
				return fmt.Errorf("while clearing gradient of value %d: %w", cur.ID, err)
			}
		}
	}

	for _, cur := range order {
		if !needsGrad[cur] {
			continue
		}

		// The nodes processed before us have filled up cur.DJDY with the full
		// gradient of the loss with respect to the output of this node.
		var err error
		switch cur.Op {
		case OpConcrete:
			// Nothing to do --- this node has no inputs.

		case OpAdd:
			for _, inp := range cur.X {
				if err == nil && needsGrad[inp] {
					err = acc.AddInto(inp.DJDY, cur.DJDY)
				}
			}

		case OpReLU:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.ReLUBackprop(x.Y, cur.DJDY, x.DJDY)
			}

		case OpDenseLayer:
			// y = x * transpose(w) + b
			w, x, b := cur.X[0], cur.X[1], cur.X[2]
			if needsGrad[w] {
				err = acc.BackpropDjdw(x.Y, cur.DJDY, w.DJDY)
			}
			if err == nil && needsGrad[b] {
				err = acc.BackpropDjdb(cur.DJDY, b.DJDY)
			}
			if err == nil && needsGrad[x] {
				err = acc.BackpropDjdx(cur.DJDY, w.Y, x.DJDY)
			}

		case OpConv2D:
			w, x, b := cur.X[0], cur.X[1], cur.X[2]
			if needsGrad[w] {
				err = acc.Conv2DBackpropDjdw(x.Y, cur.DJDY, w.DJDY, cur.Conv)
			}
			if err == nil && needsGrad[b] {
				// The bias is added at every output pixel, so its gradient
				// sums djdy over all of them.
				err = acc.BackpropDjdb(cur.DJDY, b.DJDY)
			}
			if err == nil && needsGrad[x] {
				err = acc.Conv2DBackpropDjdx(cur.DJDY, w.Y, x.DJDY, cur.Conv)
			}

		case OpReshape:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.AddInto(x.DJDY, cur.DJDY)
			}

		case OpEmbedding:
			w, ids := cur.X[0], cur.X[1]
			if needsGrad[ids] {
				// The output is piecewise constant in the IDs, so a gradient
				// with respect to them would be meaningless (and silently
				// zero).
				err = fmt.Errorf("token IDs (value %d) can't have a gradient; is RequiresGrad set, or do they depend on a parameter?", ids.ID)
			}
			if err == nil && needsGrad[w] {
				err = acc.EmbeddingBackpropDjdw(ids.Y, cur.DJDY, w.DJDY)
			}

		default:
			err = fmt.Errorf("unknown op %v", cur.Op)
		}
		if err != nil {
			return fmt.Errorf("while backpropagating through value %d (op %v): %w", cur.ID, cur.Op, err)
		}
	}

	return nil
}
