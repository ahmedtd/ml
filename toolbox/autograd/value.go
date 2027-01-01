package autograd

import (
	"fmt"
	"maps"
	"math"
	"math/rand"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/matmul"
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
	OpMul
	OpActivation
	OpMatMul
	OpPermute
	OpSoftmax
	OpNormalize
	OpSlice
	OpConcat
	OpRope
	OpAttention
	OpGatedDeltaRule
	OpConvTranspose2D
	OpLSTM
	OpAddRows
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

	// Init16, if non-nil, makes Y a 16-bit tensor of type Init16Type (see
	// toolbox.Accelerator.Alloc16), into which these raw bits are uploaded
	// when the node is allocated.  See Concrete16.
	Init16     []uint16
	Init16Type tensor.DType

	// Init8 is like Init16, for an F8E4M3 tensor.  See Concrete8.
	Init8 []uint8

	// InitQ is like Init16, for a tensor in the block-quantized format
	// InitQType.  See ConcreteQuant.
	InitQ     []byte
	InitQType tensor.DType

	// Conv holds the stride and padding of an OpConv2D or OpConvTranspose2D
	// node.
	Conv conv.Params

	// Act is the function of an OpActivation node.
	Act act.Activation

	// MatMul holds the transposes and scale of an OpMatMul node.  Its
	// Accumulate is always false.
	MatMul matmul.Params

	// Scale multiplies the scores of an OpAttention node.
	Scale float32

	// Perm is the axis permutation of an OpPermute node.
	Perm []int

	// Eps and Center configure an OpNormalize node; see
	// toolbox.Accelerator.Normalize.
	Eps    float32
	Center bool

	// Axis is the axis of an OpSlice or OpConcat node, and Start is where an
	// OpSlice node's block starts along it.
	Axis, Start int

	// Reverse makes an OpLSTM node run from the last step to the first.
	Reverse bool

	// Trainable marks a parameter: a concrete value that an optimizer should
	// update using DJDY.  See Parameter.
	Trainable bool

	// RequiresGrad asks Backpropagate to compute DJDY for this node even if it
	// isn't Trainable and doesn't depend on anything Trainable (for example,
	// to get the gradient of the loss with respect to the graph's input).
	RequiresGrad bool

	// initDropped records a DropInit, after which the node can't be
	// allocated again.
	initDropped bool

	// borrowed records that Y belongs to someone else (see Borrow), so
	// Release mustn't free it.
	borrowed bool

	// acc is the accelerator the tensors below were allocated on, or nil.
	acc toolbox.Accelerator

	// The output of this node, filled out during forward evaluation.
	Y toolbox.Tensor

	// Gradient of loss with respect to output, filled out during
	// backpropagation.  It is only allocated for nodes that need it: see
	// Allocate.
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

// Concrete16 makes a leaf node holding 16-bit values of type dtype
// (tensor.F16 or tensor.BF16), given as raw bits (as stored in a
// safetensors file).  It's for large frozen weights: its tensor takes half
// the memory of a float32 one, and it can only be used as the weight table
// of Linear, DenseLayer, or EmbeddingFrom.  It can't be trainable, but
// gradients flow through Linear to its input.
func Concrete16(dtype tensor.DType, bits []uint16, shape ...int) *Value {
	if !dtype.Is16() {
		panic(fmt.Sprintf("Concrete16: %v isn't a 16-bit format", dtype))
	}
	if tensor.Size(shape) != len(bits) {
		panic(fmt.Sprintf("Concrete16: %d values for shape %v", len(bits), shape))
	}
	return &Value{
		Op:         OpConcrete,
		Shape:      slices.Clone(shape),
		Init16:     bits,
		Init16Type: dtype,
	}
}

// Concrete8 is Concrete16 for tensor.F8E4M3 values, as stored in an "fp8"
// safetensors file.
func Concrete8(bits []uint8, shape ...int) *Value {
	if tensor.Size(shape) != len(bits) {
		panic(fmt.Sprintf("Concrete8: %d values for shape %v", len(bits), shape))
	}
	return &Value{
		Op:    OpConcrete,
		Shape: slices.Clone(shape),
		Init8: bits,
	}
}

// ConcreteQuant is Concrete16 for a block-quantized format (tensor.Q8_0,
// Q4_K or Q6_K), given its blocks as stored in a GGUF file.  The last
// dimension of shape must be a whole number of blocks.
func ConcreteQuant(dtype tensor.DType, blocks []byte, shape ...int) *Value {
	n, err := dtype.QuantBytes(shape)
	if err != nil {
		panic(fmt.Sprintf("ConcreteQuant: %v", err))
	}
	if len(blocks) != n {
		panic(fmt.Sprintf("ConcreteQuant: %d bytes for %v %v, which takes %d", len(blocks), dtype, shape, n))
	}
	return &Value{
		Op:        OpConcrete,
		Shape:     slices.Clone(shape),
		InitQ:     blocks,
		InitQType: dtype,
	}
}

// ConcreteF16 is Concrete16 for IEEE half-precision values.
func ConcreteF16(bits []uint16, shape ...int) *Value {
	return Concrete16(tensor.F16, bits, shape...)
}

// Parameter is like Concrete, but marks the value as trainable, so that
// optimizers such as Adam will update it.
func Parameter(y *array.AF32) *Value {
	v := Concrete(y)
	v.Trainable = true
	return v
}

// Add constructs an OpAdd node, a + b elementwise.  b may be broadcast: its
// shape must be a suffix of a's (see toolbox.Accelerator), as for a bias or
// an attention mask.
func Add(a, b *Value) *Value {
	checkSuffix("Add", a, b)
	return &Value{
		Op:    OpAdd,
		X:     []*Value{a, b},
		Shape: slices.Clone(a.Shape),
	}
}

func checkSuffix(op string, a, b *Value) {
	if len(b.Shape) > len(a.Shape) || !slices.Equal(b.Shape, a.Shape[len(a.Shape)-len(b.Shape):]) {
		panic(fmt.Sprintf("%s: shape %v isn't a suffix of %v", op, b.Shape, a.Shape))
	}
}

// DenseLayer is a helper construct an OpDenseLayer node.  It has good
// initialization for weights.
//   - w (outputSize, inputSize)
//   - x (batchSize..., inputSize)
//   - b (outputSize)
//
// Result has shape (batchSize..., outputSize)
func DenseLayer(inputSize, outputSize int, x *Value, r *rand.Rand) (*Value /*v*/, *Value /*w*/, *Value /*b*/) {
	if len(x.Shape) < 2 || x.Shape[len(x.Shape)-1] != inputSize {
		panic(fmt.Sprintf("DenseLayer input has shape %v, want (batchSize..., %d)", x.Shape, inputSize))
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

	return Linear(x, w, b), w, b
}

// Linear constructs an OpDenseLayer node from existing weights, such as
// pretrained ones: y = x * transpose(w) + b.
//   - x (batchSize..., inputSize)
//   - w (outputSize, inputSize)
//   - b (outputSize), or nil for no bias (a zero, non-trainable bias is
//     used)
//
// Result has shape (batchSize..., outputSize).
func Linear(x, w, b *Value) *Value {
	if len(w.Shape) != 2 {
		panic(fmt.Sprintf("Linear: weights must be rank 2 (outputSize, inputSize), got shape %v", w.Shape))
	}
	outputSize, inputSize := w.Shape[0], w.Shape[1]
	if len(x.Shape) < 2 || x.Shape[len(x.Shape)-1] != inputSize {
		panic(fmt.Sprintf("Linear: input has shape %v, want (batchSize..., %d)", x.Shape, inputSize))
	}
	if b == nil {
		b = Concrete(array.MakeAF32(outputSize))
	} else if !slices.Equal(b.Shape, []int{outputSize}) {
		panic(fmt.Sprintf("Linear: bias has shape %v, want (%d)", b.Shape, outputSize))
	}
	return &Value{
		Op:    OpDenseLayer,
		X:     []*Value{w, x, b},
		Shape: append(slices.Clone(x.Shape[:len(x.Shape)-1]), outputSize),
	}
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
	return Conv2D(x, w, b, p), w, b
}

// Conv2D constructs an OpConv2D node from existing weights, such as
// pretrained ones (PyTorch's (out, in, kh, kw) weights must be permuted to
// (out, kh, kw, in) first).
//   - x (N, H, W, Cin)
//   - w (Cout, kh, kw, Cin)
//   - b (Cout)
//
// Result has shape (N, OH, OW, Cout).  It panics if the shapes and params are
// inconsistent.
func Conv2D(x, w, b *Value, p conv.Params) *Value {
	g, err := conv.NewGeometry("x", x.Shape, "w", w.Shape, p)
	if err != nil {
		panic(fmt.Sprintf("Conv2D: %v", err))
	}
	if !slices.Equal(b.Shape, []int{w.Shape[0]}) {
		panic(fmt.Sprintf("Conv2D: bias has shape %v, want (%d)", b.Shape, w.Shape[0]))
	}
	return &Value{
		Op:    OpConv2D,
		X:     []*Value{w, x, b},
		Conv:  p,
		Shape: g.OutputShape(),
	}
}

// ConvTranspose2D is a transposed convolution plus bias, as in
// torch.nn.ConvTranspose2d, usually to upsample by its stride: each input
// pixel adds a copy of the kernel, times its value, into the output.  It's
// the gradient of Conv2D with respect to its input, with the same w and p.
//   - x (N, H, W, Cin)
//   - w (Cin, kh, kw, Cout): PyTorch's (in, out, kh, kw) weights must be
//     permuted to (in, kh, kw, out) first
//   - b (Cout), or nil for no bias
//
// p's padding is removed from each side of the output.  outPadH and outPadW,
// PyTorch's output_padding, are extra rows and columns at the output's end,
// fewer than the stride.
//
// Result has shape (N, OH, OW, Cout), where OH = (H-1)*StrideH - 2*PadH + kh +
// outPadH, and OW likewise.  It panics if the shapes and params are
// inconsistent.
func ConvTranspose2D(x, w, b *Value, p conv.Params, outPadH, outPadW int) *Value {
	if len(x.Shape) != 4 || len(w.Shape) != 4 || x.Shape[3] != w.Shape[0] {
		panic(fmt.Sprintf("ConvTranspose2D: x has shape %v and w %v, want (N, H, W, Cin) and (Cin, kh, kw, Cout)", x.Shape, w.Shape))
	}
	if outPadH < 0 || outPadW < 0 || outPadH >= p.StrideH || outPadW >= p.StrideW {
		panic(fmt.Sprintf("ConvTranspose2D: output padding (%d, %d) must be at least 0 and less than the stride (%d, %d)", outPadH, outPadW, p.StrideH, p.StrideW))
	}
	shape := []int{
		x.Shape[0],
		(x.Shape[1]-1)*p.StrideH - 2*p.PadH + w.Shape[1] + outPadH,
		(x.Shape[2]-1)*p.StrideW - 2*p.PadW + w.Shape[2] + outPadW,
		w.Shape[3],
	}
	// The convolution that this is the gradient of takes shape to x.Shape.
	g, err := conv.NewGeometry("the output", shape, "w", w.Shape, p)
	if err != nil {
		panic(fmt.Sprintf("ConvTranspose2D: %v", err))
	}
	if !slices.Equal(g.OutputShape(), x.Shape) {
		panic(fmt.Sprintf("ConvTranspose2D: x has shape %v, but the output %v convolves to %v", x.Shape, shape, g.OutputShape()))
	}
	y := &Value{
		Op:    OpConvTranspose2D,
		X:     []*Value{w, x},
		Conv:  p,
		Shape: shape,
	}
	if b == nil {
		return y
	}
	if !slices.Equal(b.Shape, []int{w.Shape[3]}) {
		panic(fmt.Sprintf("ConvTranspose2D: bias has shape %v, want (%d)", b.Shape, w.Shape[3]))
	}
	return Add(y, b)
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

// Mul constructs an OpMul node, a * b elementwise.  b may be broadcast, as
// for Add.
func Mul(a, b *Value) *Value {
	checkSuffix("Mul", a, b)
	return &Value{
		Op:    OpMul,
		X:     []*Value{a, b},
		Shape: slices.Clone(a.Shape),
	}
}

// Activate constructs an OpActivation node, f(x) elementwise.
func Activate(f act.Activation, x *Value) *Value {
	if err := f.Check(); err != nil {
		panic(fmt.Sprintf("Activate: %v", err))
	}
	return &Value{
		Op:    OpActivation,
		X:     []*Value{x},
		Shape: slices.Clone(x.Shape),
		Act:   f,
	}
}

// MatMul constructs an OpMatMul node, a batched matrix product of a and b.
// See package matmul; p.Accumulate must be false.
func MatMul(a, b *Value, p matmul.Params) *Value {
	if p.Accumulate {
		panic("MatMul: Accumulate is not meaningful in a graph")
	}
	yShape := append(slices.Clone(a.Shape[:max(len(a.Shape)-2, 0)]), 0, 0)
	// Find M and N with a provisional geometry; NewGeometry checks the rest.
	if len(a.Shape) >= 2 && len(b.Shape) >= 2 {
		m, n := a.Shape[len(a.Shape)-2], b.Shape[len(b.Shape)-1]
		if p.TransA {
			m = a.Shape[len(a.Shape)-1]
		}
		if p.TransB {
			n = b.Shape[len(b.Shape)-2]
		}
		yShape[len(yShape)-2], yShape[len(yShape)-1] = m, n
	}
	if _, err := matmul.NewGeometry("a", a.Shape, "b", b.Shape, "y", yShape, p); err != nil {
		panic(fmt.Sprintf("MatMul: %v", err))
	}
	return &Value{
		Op:     OpMatMul,
		X:      []*Value{a, b},
		Shape:  yShape,
		MatMul: p,
	}
}

// Permute constructs an OpPermute node: axis d of the result is axis perm[d]
// of x.  For example, Permute(x, 0, 2, 1, 3) turns (B, T, H, D) into
// (B, H, T, D).  If the permutation keeps the order of the axes longer than
// 1, as when T is 1 in that example, the elements stay in order, so it's a
// Reshape.
func Permute(x *Value, perm ...int) *Value {
	shape, err := tensor.PermuteShape(x.Shape, perm)
	if err != nil {
		panic(fmt.Sprintf("Permute: %v", err))
	}
	if keepsOrder(x.Shape, perm) {
		return Reshape(x, shape...)
	}
	return &Value{
		Op:    OpPermute,
		X:     []*Value{x},
		Shape: shape,
		Perm:  slices.Clone(perm),
	}
}

// keepsOrder reports whether permuting shape by perm leaves the axes longer
// than 1 in the same order.
func keepsOrder(shape, perm []int) bool {
	last := -1
	for _, a := range perm {
		if shape[a] == 1 {
			continue
		}
		if a < last {
			return false
		}
		last = a
	}
	return true
}

// Softmax constructs an OpSoftmax node, a softmax over x's last axis.
func Softmax(x *Value) *Value {
	if len(x.Shape) == 0 {
		panic("Softmax: input must have rank at least 1")
	}
	return &Value{
		Op:    OpSoftmax,
		X:     []*Value{x},
		Shape: slices.Clone(x.Shape),
	}
}

// Normalize constructs an OpNormalize node, which normalizes x over its last
// axis without an affine transform: LayerNorm if center, else RMSNorm.  See
// toolbox.Accelerator.Normalize.
func Normalize(x *Value, eps float32, center bool) *Value {
	if len(x.Shape) == 0 {
		panic("Normalize: input must have rank at least 1")
	}
	return &Value{
		Op:     OpNormalize,
		X:      []*Value{x},
		Shape:  slices.Clone(x.Shape),
		Eps:    eps,
		Center: center,
	}
}

// LayerNorm is LayerNorm over x's last axis with weight w and bias b, both
// of shape (D), as in torch.nn.LayerNorm.
func LayerNorm(x, w, b *Value, eps float32) *Value {
	return Add(Mul(Normalize(x, eps, true), w), b)
}

// RMSNorm is RMSNorm over x's last axis with weight w, of shape (D), as in
// T5's T5LayerNorm.  (Gemma's RMSNorm scales by 1 + w; pass w + 1.)
func RMSNorm(x, w *Value, eps float32) *Value {
	return Mul(Normalize(x, eps, false), w)
}

func ReLUValue(x *Value) *Value {
	return &Value{
		Op:    OpReLU,
		X:     []*Value{x},
		Shape: slices.Clone(x.Shape),
	}
}

// Allocate allocates on acc, for every node reachable from roots: Y, if the
// node doesn't have it yet, uploading the node's Init; and DJDY, for the roots
// and for the nodes whose gradient Backpropagate computes (see
// Backpropagate).  Other nodes get no DJDY, so a frozen graph takes no
// gradient memory.  It is an error for a node to already be allocated on a
// different accelerator.
//
// ForwardEvaluate and Backpropagate allocate what they need, so Allocate is
// only needed to get at the roots' DJDY before the first Backpropagate.
func Allocate(acc toolbox.Accelerator, roots []*Value) error {
	if err := allocateValues(acc, roots); err != nil {
		return err
	}
	order := TopologicalSort(roots)
	needsGrad := gradientNeeds(order)
	for _, v := range order {
		if v.DJDY != nil || !(needsGrad[v] || slices.Contains(roots, v)) {
			continue
		}
		if v.Init8 != nil {
			return fmt.Errorf("value %d is %v, which can't have a gradient; is it Trainable or RequiresGrad?", v.ID, tensor.F8E4M3)
		}
		if v.InitQ != nil {
			return fmt.Errorf("value %d is %v, which can't have a gradient; is it Trainable or RequiresGrad?", v.ID, v.InitQType)
		}
		if v.Init16 != nil {
			return fmt.Errorf("value %d is %v, which can't have a gradient; is it Trainable or RequiresGrad?", v.ID, v.Init16Type)
		}
		djdy, err := acc.Alloc(v.Shape...)
		if err != nil {
			return fmt.Errorf("while allocating gradient of value %d: %w", v.ID, err)
		}
		v.DJDY = djdy
	}
	return nil
}

// AllocateValues allocates Y for every node reachable from roots that
// doesn't have it, uploading each node's Init, but no gradients.  It's for
// uploading weights ahead of time, for example to then DropInit them.
func AllocateValues(acc toolbox.Accelerator, roots []*Value) error {
	return allocateValues(acc, roots)
}

// allocateValues is AllocateValues.
func allocateValues(acc toolbox.Accelerator, roots []*Value) error {
	for _, v := range TopologicalSort(roots) {
		if err := allocateValue(acc, v, nil); err != nil {
			return err
		}
	}
	return nil
}

// allocateValue allocates v's Y if it doesn't have one, taking it from
// y if that's non-nil.
func allocateValue(acc toolbox.Accelerator, v *Value, y toolbox.Tensor) error {
	if v.acc == acc {
		return nil
	}
	if v.acc != nil {
		return fmt.Errorf("value %d is allocated on a different accelerator", v.ID)
	}
	if v.initDropped {
		return fmt.Errorf("value %d was freed after DropInit, so its value is gone", v.ID)
	}
	var err error
	switch {
	case y != nil:
	case v.Init16 != nil:
		y, err = acc.Alloc16(v.Init16Type, v.Shape...)
	case v.Init8 != nil:
		y, err = acc.Alloc8(v.Shape...)
	case v.InitQ != nil:
		y, err = acc.AllocQuant(v.InitQType, v.Shape...)
	default:
		y, err = acc.Alloc(v.Shape...)
	}
	if err != nil {
		return fmt.Errorf("while allocating value %d: %w", v.ID, err)
	}
	switch {
	case v.Init16 != nil:
		err = acc.Upload16(y, v.Init16)
	case v.Init8 != nil:
		err = acc.Upload8(y, v.Init8)
	case v.InitQ != nil:
		err = acc.UploadQuant(y, v.InitQ)
	case v.Init != nil:
		err = acc.Upload(y, v.Init)
	}
	if err != nil {
		acc.Free(y)
		return fmt.Errorf("while uploading value %d: %w", v.ID, err)
	}
	v.acc, v.Y = acc, y
	return nil
}

// gradientNeeds reports, for each node of order (a TopologicalSort), whether
// Backpropagate computes its gradient: whether it is Trainable, has
// RequiresGrad, or has an input that needs its gradient.
func gradientNeeds(order []*Value) map[*Value]bool {
	needsGrad := make(map[*Value]bool, len(order))
	// order has consumers before inputs, so walk it backward to see each
	// node's inputs first.
	for i := len(order) - 1; i >= 0; i-- {
		cur := order[i]
		needs := cur.Trainable || cur.RequiresGrad
		for _, inp := range cur.X {
			needs = needs || needsGrad[inp]
		}
		needsGrad[cur] = needs
	}
	return needsGrad
}

// Free releases the accelerator tensors of every node reachable from roots,
// so that the graph may be allocated again (on the same or another
// accelerator).  Each node's Init is kept, but not updated: a trained
// parameter's value is lost unless it was downloaded first.
func Free(roots []*Value) {
	Release(TopologicalSort(roots)...)
}

// Release is Free for just the given nodes, not what they depend on: for
// example, to free a graph's inputs and outputs but not the weights it shares
// with other graphs.
func Release(vs ...*Value) {
	for _, v := range vs {
		if v.acc == nil {
			continue
		}
		if v.borrowed {
			v.Y, v.borrowed = nil, false
		}
		for _, t := range []toolbox.Tensor{v.Y, v.DJDY, v.AdamM, v.AdamV} {
			if t != nil {
				v.acc.Free(t)
			}
		}
		v.acc, v.Y, v.DJDY, v.AdamM, v.AdamV = nil, nil, nil, nil, nil
	}
}

// Zeros makes a leaf node like Concrete, which is all zeros when it's
// allocated, without a host copy of the zeros.
func Zeros(shape ...int) *Value {
	return &Value{Op: OpConcrete, Shape: slices.Clone(shape)}
}

// Set uploads a into the node's value, allocating the node on acc if needed.
// It is typically used to feed a new batch into a Concrete input.
func (v *Value) Set(acc toolbox.Accelerator, a *array.AF32) error {
	if err := allocateValue(acc, v, nil); err != nil {
		return err
	}
	return acc.Upload(v.Y, a)
}

// Borrow makes a leaf (a Concrete or Zeros node) hold t, a tensor on acc of
// its shape (and any type), which the caller keeps: Release and Free don't
// free it, and the caller mustn't free it while the leaf may be evaluated.
// It may be called again, with another tensor, to swap them: for example,
// to run a graph with weights from a cache, or on the output of another
// graph without copying it. The leaf mustn't hold a tensor of its own.
func (v *Value) Borrow(acc toolbox.Accelerator, t toolbox.Tensor) error {
	switch {
	case v.Op != OpConcrete:
		return fmt.Errorf("value %d isn't a leaf", v.ID)
	case v.acc != nil && !v.borrowed:
		return fmt.Errorf("value %d holds a tensor of its own", v.ID)
	case !slices.Equal(t.Shape(), v.Shape):
		return fmt.Errorf("value %d has shape %v, but the tensor has %v", v.ID, v.Shape, t.Shape())
	}
	v.acc, v.Y, v.borrowed = acc, t, true
	return nil
}

// Set16 uploads raw 16-bit values into a 16-bit node (see Concrete16),
// allocating it on acc if needed.  Like Set, it takes effect after the
// operations already queued, so a graph's weights can be swapped between
// evaluations: for example, to run each block of a large model with one set
// of weight tensors, streaming each block's weights in turn.
func (v *Value) Set16(acc toolbox.Accelerator, bits []uint16) error {
	if v.Init16 == nil && !v.Init16Type.Is16() {
		return fmt.Errorf("value %d isn't 16-bit", v.ID)
	}
	if err := allocateValue(acc, v, nil); err != nil {
		return err
	}
	return acc.Upload16(v.Y, bits)
}

// Set8 is Set16 for a node made by Concrete8.
func (v *Value) Set8(acc toolbox.Accelerator, bits []uint8) error {
	if v.Init8 == nil && (v.Y == nil || v.Y.DType() != tensor.F8E4M3) {
		return fmt.Errorf("value %d isn't 8-bit", v.ID)
	}
	if err := allocateValue(acc, v, nil); err != nil {
		return err
	}
	return acc.Upload8(v.Y, bits)
}

// DropInit releases the host copy of the node's initial value (Init, Init16,
// Init8 or InitQ), which is no longer needed once it has been uploaded: for a large
// model on a GPU, that halves the process's memory.  The node must be
// allocated.  Afterwards, Free loses the value for good: the node can't be
// allocated again.
func (v *Value) DropInit() error {
	if v.acc == nil {
		return fmt.Errorf("value %d is not allocated", v.ID)
	}
	v.Init, v.Init16, v.Init8, v.InitQ = nil, nil, nil, nil
	v.initDropped = true
	return nil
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
	if v.acc == nil || v.DJDY == nil {
		return fmt.Errorf("value %d has no gradient allocated", v.ID)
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
	if err := allocateValues(acc, roots); err != nil {
		return err
	}
	order := TopologicalSort(roots)
	slices.Reverse(order)
	for _, cur := range order {
		if err := evaluate(acc, cur); err != nil {
			return err
		}
	}
	return nil
}

// Infer is ForwardEvaluate for a graph that won't be backpropagated, using
// as little memory as it can: each intermediate node's output tensor is
// recycled for a later node as soon as all the node's consumers have run, so
// the peak memory is the live activations rather than all of them.
//
// Afterwards the roots hold their values, and so do the leaves (Concrete
// values) and any node that was already allocated before the call; the
// other intermediate nodes are left unallocated.  Infer may be called again,
// for example after Set on an input.
func Infer(acc toolbox.Accelerator, roots []*Value) error {
	in := NewInferrer(acc)
	defer in.Close()
	return in.Infer(roots)
}

// Inferrer runs Infer repeatedly, keeping its pool of recycled tensors
// between calls, so that evaluating the same graph (or graphs with the same
// shapes) again allocates nothing.  Close frees the pool.
//
// When a graph runs again, each node gets the tensor it had the last time
// if that's free, so that the graph uses the same tensors in the same places
// at every run, as an accelerator that caches its setup for each
// combination of tensors (like wgpuops) needs to run it quickly.  Taking
// whichever pooled tensor came first would shuffle them from run to run.
type Inferrer struct {
	acc  toolbox.Accelerator
	pool map[int][]toolbox.Tensor // by size
	// slot numbers the tensors that Infer allocated, so that they can be
	// recognized after a reshape, which makes a new Tensor.
	slot     map[toolbox.Tensor]int
	nextSlot int
	// last is the slot of the tensor that each node had the last time.
	last map[*Value]int
}

// NewInferrer makes an Inferrer for acc.
func NewInferrer(acc toolbox.Accelerator) *Inferrer {
	return &Inferrer{acc: acc, pool: map[int][]toolbox.Tensor{}, slot: map[toolbox.Tensor]int{}, last: map[*Value]int{}}
}

// Close frees the pooled tensors.
func (in *Inferrer) Close() {
	for _, ts := range in.pool {
		for _, t := range ts {
			in.acc.Free(t)
		}
	}
	clear(in.pool)
	clear(in.slot)
	clear(in.last)
}

// reshaped records that t is now old, reshaped.
func (in *Inferrer) reshaped(old, t toolbox.Tensor) {
	if s, ok := in.slot[old]; ok {
		delete(in.slot, old)
		in.slot[t] = s
	}
}

// take removes a tensor from ts for node v: the one it had last time if
// it's there, or else the last.
func (in *Inferrer) take(ts []toolbox.Tensor, v *Value) (toolbox.Tensor, []toolbox.Tensor) {
	i := len(ts) - 1
	if s, ok := in.last[v]; ok {
		for j, t := range ts {
			if in.slot[t] == s {
				i = j
				break
			}
		}
	}
	t := ts[i]
	return t, slices.Delete(ts, i, i+1)
}

// Infer is Infer(acc, roots), taking intermediate tensors from the pool and
// returning them to it.
func (in *Inferrer) Infer(roots []*Value) error {
	acc := in.acc
	order := TopologicalSort(roots)
	slices.Reverse(order)

	// How many consumers of each node haven't run yet, and one of them.
	pending := map[*Value]int{}
	consumer := map[*Value]*Value{}
	for _, cur := range order {
		for _, inp := range distinct(cur.X) {
			pending[inp]++
			consumer[inp] = cur
		}
	}
	// fused marks the OpMul nodes whose product the OpNormalize node they
	// multiply has already computed, into its own tensor.  See
	// fusesNormalizeMul.
	nm, _ := acc.(normalizeMuler)
	fused := map[*Value]bool{}

	// recycled marks the nodes whose tensors Infer took from the pool or
	// allocated, and so may return to the pool.  Tensors are pooled by size,
	// and reshaped to fit: every forward operation overwrites its whole
	// output, so stale contents don't matter.  Reusing a tensor right after
	// its last reader was queued is safe, since an accelerator runs
	// operations in order.
	recycled := map[*Value]bool{}
	pool := in.pool
	key := func(shape []int) int { return tensor.Size(shape) }
	// demand counts the nodes of each size still to be given a tensor.  A
	// tensor of a size that no later node needs is idle: idle tensors are
	// freed before anything new is allocated, so that a graph whose sizes
	// change as it goes (an image decoder, say) doesn't hold tensors of
	// every size at once.  If nothing new is allocated, as when the same
	// graph runs again, they go back to the pool at the end.
	demand := map[int]int{}
	needsTensor := func(v *Value) bool {
		return v.acc == nil && v.Op != OpConcrete && v.Op != OpAddRows && !slices.Contains(roots, v)
	}
	for _, cur := range order {
		if needsTensor(cur) {
			demand[key(cur.Shape)]++
		}
	}
	// Forget the nodes of graphs that have gone, if there are many.
	if len(in.last) > 4*len(order) {
		inGraph := map[*Value]bool{}
		for _, v := range order {
			inGraph[v] = true
		}
		maps.DeleteFunc(in.last, func(v *Value, _ int) bool { return !inGraph[v] })
	}
	var idle []toolbox.Tensor
	for k, ts := range pool {
		if demand[k] == 0 {
			idle = append(idle, ts...)
			delete(pool, k)
		}
	}
	defer func() {
		for _, t := range idle {
			k := key(t.Shape())
			pool[k] = append(pool[k], t)
		}
	}()

	// retire records that cur has read its inputs, recycling the tensors of
	// those with no readers left.
	retire := func(cur *Value) {
		for _, inp := range distinct(cur.X) {
			pending[inp]--
			if pending[inp] == 0 && recycled[inp] {
				if k := key(inp.Shape); demand[k] > 0 {
					pool[k] = append(pool[k], inp.Y)
				} else {
					idle = append(idle, inp.Y)
				}
				inp.acc, inp.Y = nil, nil
			}
		}
	}

	for _, cur := range order {
		if cur.Op == OpAddRows {
			if slices.Contains(roots, cur) {
				return fmt.Errorf("value %d is a root, but AddRows has no tensor of its own", cur.ID)
			}
			if err := addRows(acc, cur); err != nil {
				return fmt.Errorf("while evaluating value %d (AddRows): %w", cur.ID, err)
			}
			// It only borrows its input's tensor while the graph runs.
			defer func() { cur.acc, cur.Y = nil, nil }()
			retire(cur)
			continue
		}
		if fused[cur] {
			// Take the product from the OpNormalize node, which has no
			// other consumer, as a reshape takes its input's tensor.
			inp, w := cur.X[0], cur.X[1]
			demand[key(cur.Shape)]--
			cur.acc, cur.Y = acc, inp.Y
			inp.acc, inp.Y = nil, nil
			pending[inp], recycled[inp] = 0, false
			pending[w]--
			recycled[cur] = true
			in.last[cur] = in.slot[cur.Y]
			continue
		}
		var y toolbox.Tensor
		if inp := firstInput(cur); cur.Op == OpReshape && needsTensor(cur) && recycled[inp] && pending[inp] == 1 {
			// The reshape is the last reader of its input, so it can have
			// the input's tensor, without copying it.
			y, err := acc.Reshape(inp.Y, cur.Shape...)
			if err != nil {
				return err
			}
			in.reshaped(inp.Y, y)
			demand[key(cur.Shape)]--
			inp.acc, inp.Y = nil, nil
			pending[inp], recycled[inp] = 0, false
			cur.acc, cur.Y = acc, y
			recycled[cur] = true
			continue
		}
		if needsTensor(cur) {
			k := key(cur.Shape)
			demand[k]--
			if ts := pool[k]; len(ts) > 0 {
				y, pool[k] = in.take(ts, cur)
				if !slices.Equal(y.Shape(), cur.Shape) {
					old := y
					var err error
					if y, err = acc.Reshape(y, cur.Shape...); err != nil {
						return err
					}
					in.reshaped(old, y)
				}
			} else {
				for _, t := range idle {
					acc.Free(t)
					delete(in.slot, t)
				}
				idle = nil
			}
			recycled[cur] = true
		}
		if err := allocateValue(acc, cur, y); err != nil {
			if y != nil {
				acc.Free(y)
				delete(in.slot, y)
			}
			return err
		}
		if recycled[cur] {
			if _, ok := in.slot[cur.Y]; !ok {
				in.slot[cur.Y] = in.nextSlot
				in.nextSlot++
			}
			in.last[cur] = in.slot[cur.Y]
		}
		if m := consumer[cur]; nm != nil && recycled[cur] && pending[cur] == 1 && fusesNormalizeMul(cur, m) && needsTensor(m) {
			if err := nm.NormalizeMul(cur.X[0].Y, m.X[1].Y, cur.Y, cur.Eps, cur.Center); err != nil {
				return err
			}
			fused[m] = true
		} else if err := evaluate(acc, cur); err != nil {
			return err
		}
		retire(cur)
	}
	return nil
}

// normalizeMuler is implemented by accelerators that can compute
// Mul(Normalize(x), w), for w along x's last axis, in one operation, as for
// RMSNorm.
type normalizeMuler interface {
	NormalizeMul(x, w, y toolbox.Tensor, eps float32, center bool) error
}

// fusesNormalizeMul reports whether OpNormalize node n's product with a
// weight, OpMul node m, can be computed with NormalizeMul: m multiplies n by
// a vector along its last axis, already on the accelerator.  (The caller
// checks that m is n's only consumer.)
func fusesNormalizeMul(n, m *Value) bool {
	if n.Op != OpNormalize || m == nil || m.Op != OpMul || m.X[0] != n {
		return false
	}
	w := m.X[1]
	return w != n && w.Op == OpConcrete && w.Y != nil && len(n.Shape) > 0 &&
		tensor.Size(w.Shape) == n.Shape[len(n.Shape)-1]
}

// distinct returns vs without repeats, preserving order.
func distinct(vs []*Value) []*Value {
	var out []*Value
	for _, v := range vs {
		if !slices.Contains(out, v) {
			out = append(out, v)
		}
	}
	return out
}

// evaluate computes cur.Y from its inputs' Y.
func evaluate(acc toolbox.Accelerator, cur *Value) error {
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

	case OpConvTranspose2D:
		// The operation adds into its output.
		w, x := cur.X[0], cur.X[1]
		if err = acc.Zero(cur.Y); err == nil {
			err = acc.Conv2DBackpropDjdx(x.Y, w.Y, cur.Y, cur.Conv)
		}

	case OpReshape:
		err = acc.Copy(cur.Y, cur.X[0].Y)

	case OpEmbedding:
		w, ids := cur.X[0], cur.X[1]
		err = acc.Embedding(w.Y, ids.Y, cur.Y)

	case OpMul:
		err = acc.Mul(cur.X[0].Y, cur.X[1].Y, cur.Y)

	case OpActivation:
		err = acc.Activation(cur.Act, cur.X[0].Y, cur.Y)

	case OpMatMul:
		err = acc.MatMul(cur.X[0].Y, cur.X[1].Y, cur.Y, cur.MatMul)

	case OpPermute:
		err = acc.Permute(cur.X[0].Y, cur.Y, cur.Perm, false)

	case OpSoftmax:
		err = acc.Softmax(cur.X[0].Y, cur.Y)

	case OpNormalize:
		err = acc.Normalize(cur.X[0].Y, cur.Y, cur.Eps, cur.Center)

	case OpSlice:
		err = acc.Slice(cur.X[0].Y, cur.Y, cur.Axis, cur.Start, false)

	case OpRope:
		err = acc.Rope(cur.X[0].Y, cur.X[1].Y, cur.X[2].Y, cur.Y, false, false)

	case OpAttention:
		err = acc.Attention(cur.X[0].Y, cur.X[1].Y, cur.X[2].Y, cur.Y, cur.Scale)

	case OpGatedDeltaRule:
		var s toolbox.Tensor
		if len(cur.X) > 5 {
			s = cur.X[5].Y
		}
		err = acc.GatedDeltaRule(cur.X[0].Y, cur.X[1].Y, cur.X[2].Y, cur.X[3].Y, cur.X[4].Y, s, cur.Y)

	case OpLSTM:
		err = acc.LSTM(cur.X[0].Y, cur.X[1].Y, cur.Y, cur.Reverse)

	case OpConcat:
		start := 0
		for _, x := range cur.X {
			if err = acc.SliceInto(x.Y, cur.Y, cur.Axis, start, false); err != nil {
				break
			}
			start += x.Shape[cur.Axis]
		}

	case OpAddRows:
		err = fmt.Errorf("AddRows is only for Infer")

	default:
		err = fmt.Errorf("unknown op %v", cur.Op)
	}
	if err != nil {
		return fmt.Errorf("while evaluating value %d (op %v): %w", cur.ID, cur.Op, err)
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
	needsGrad := gradientNeeds(order)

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
			a, b := cur.X[0], cur.X[1]
			if needsGrad[a] {
				err = acc.AddInto(a.DJDY, cur.DJDY)
			}
			if err == nil && needsGrad[b] {
				if slices.Equal(a.Shape, b.Shape) {
					err = acc.AddInto(b.DJDY, cur.DJDY)
				} else {
					// b was broadcast, so its gradient sums over the
					// repetitions.
					err = acc.BackpropDjdb(cur.DJDY, b.DJDY)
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

		case OpConvTranspose2D:
			// y is linear in w and in x: it's the x gradient of a
			// convolution from y's shape to x's, so the roles of the
			// convolution's input and output gradient swap.
			w, x := cur.X[0], cur.X[1]
			if needsGrad[w] {
				err = acc.Conv2DBackpropDjdw(cur.DJDY, x.Y, w.DJDY, cur.Conv)
			}
			if err == nil && needsGrad[x] {
				err = convTransposeBackpropX(acc, cur)
			}

		case OpReshape:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.AddInto(x.DJDY, cur.DJDY)
			}

		case OpMul:
			a, b := cur.X[0], cur.X[1]
			if needsGrad[a] {
				err = acc.MulAddInto(cur.DJDY, b.Y, a.DJDY)
			}
			if err == nil && needsGrad[b] {
				if slices.Equal(a.Shape, b.Shape) {
					err = acc.MulAddInto(cur.DJDY, a.Y, b.DJDY)
				} else {
					err = acc.MulSumInto(cur.DJDY, a.Y, b.DJDY)
				}
			}

		case OpActivation:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.ActivationBackprop(cur.Act, x.Y, cur.DJDY, x.DJDY)
			}

		case OpMatMul:
			err = matMulBackprop(acc, cur, needsGrad)

		case OpPermute:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.Permute(cur.DJDY, x.DJDY, tensor.InversePermutation(cur.Perm), true)
			}

		case OpSoftmax:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.SoftmaxBackprop(cur.Y, cur.DJDY, x.DJDY)
			}

		case OpNormalize:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.NormalizeBackprop(x.Y, cur.DJDY, x.DJDY, cur.Eps, cur.Center)
			}

		case OpSlice:
			if x := cur.X[0]; needsGrad[x] {
				err = acc.SliceInto(cur.DJDY, x.DJDY, cur.Axis, cur.Start, true)
			}

		case OpRope:
			x, cos, sin := cur.X[0], cur.X[1], cur.X[2]
			if needsGrad[cos] || needsGrad[sin] {
				err = fmt.Errorf("RoPE angles (values %d, %d) can't have a gradient", cos.ID, sin.ID)
			}
			if err == nil && needsGrad[x] {
				// A rotation's transpose is the rotation the other way.
				err = acc.Rope(cur.DJDY, cos.Y, sin.Y, x.DJDY, true, true)
			}

		case OpAttention:
			err = attentionBackprop(acc, cur, needsGrad)

		case OpGatedDeltaRule:
			err = fmt.Errorf("GatedDeltaRule (value %d) has no gradient", cur.ID)

		case OpLSTM:
			err = fmt.Errorf("LSTM (value %d) has no gradient", cur.ID)

		case OpAddRows:
			err = fmt.Errorf("AddRows (value %d) has no gradient", cur.ID)

		case OpConcat:
			start := 0
			for _, x := range cur.X {
				if needsGrad[x] {
					if err = acc.Slice(cur.DJDY, x.DJDY, cur.Axis, start, true); err != nil {
						break
					}
				}
				start += x.Shape[cur.Axis]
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

// matMulBackprop adds the gradients of an OpMatMul node into its inputs'
// DJDY.  Writing op(A) for A or its transpose (per TransA), and likewise
// op(B), the forward pass is Y = s op(A) op(B), so
//
//	d op(A) = s dY op(B)ᵀ    d op(B) = s op(A)ᵀ dY
//
// For a transposed input, the gradient of the stored matrix is the
// transpose of that.  Each case is one more MatMul, accumulating.
func matMulBackprop(acc toolbox.Accelerator, cur *Value, needsGrad map[*Value]bool) error {
	a, b := cur.X[0], cur.X[1]
	p := cur.MatMul
	s := p.EffectiveScale()
	if needsGrad[a] {
		var err error
		if !p.TransA {
			// dA = s dY op(B)ᵀ
			err = acc.MatMul(cur.DJDY, b.Y, a.DJDY, matmul.Params{TransB: !p.TransB, Scale: s, Accumulate: true})
		} else {
			// dA = (s dY op(B)ᵀ)ᵀ = s op(B) dYᵀ
			err = acc.MatMul(b.Y, cur.DJDY, a.DJDY, matmul.Params{TransA: p.TransB, TransB: true, Scale: s, Accumulate: true})
		}
		if err != nil {
			return err
		}
	}
	if needsGrad[b] {
		if !p.TransB {
			// dB = s op(A)ᵀ dY
			return acc.MatMul(a.Y, cur.DJDY, b.DJDY, matmul.Params{TransA: !p.TransA, Scale: s, Accumulate: true})
		}
		// dB = (s op(A)ᵀ dY)ᵀ = s dYᵀ op(A)
		return acc.MatMul(cur.DJDY, a.Y, b.DJDY, matmul.Params{TransA: true, TransB: p.TransA, Scale: s, Accumulate: true})
	}
	return nil
}

// convTransposeBackpropX adds the gradient of an OpConvTranspose2D node into
// its input's DJDY: the convolution of its own gradient with w.  Conv2D
// overwrites its output, so that goes through a temporary tensor.
func convTransposeBackpropX(acc toolbox.Accelerator, cur *Value) error {
	w, x := cur.X[0], cur.X[1]
	zero, err := acc.Alloc(w.Shape[0])
	if err != nil {
		return err
	}
	defer acc.Free(zero)
	g, err := acc.Alloc(x.Shape...)
	if err != nil {
		return err
	}
	defer acc.Free(g)
	if err := acc.Conv2D(w.Y, cur.DJDY, zero, g, cur.Conv); err != nil {
		return err
	}
	return acc.AddInto(x.DJDY, g)
}

// firstInput returns v's first input, or nil if it has none.
func firstInput(v *Value) *Value {
	if len(v.X) == 0 {
		return nil
	}
	return v.X[0]
}
