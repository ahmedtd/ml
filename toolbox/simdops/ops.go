// Package simdops implements tensor operations on the CPU, using simd/archsimd
// when built with GOEXPERIMENT=simd on amd64, and plain Go loops otherwise.
package simdops

import (
	"fmt"
	"slices"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/chewxy/math32"
)

// Accelerator runs tensor operations on the CPU.  It holds no state; the zero
// value is ready to use.  Its tensors are ordinary host memory, and all
// operations run synchronously.
type Accelerator struct{}

// cpuTensor is the tensor.Tensor implementation for Accelerator.  Exactly
// one of a (for F32), h (for F16 and BF16) and q (for F8E4M3 and the
// block-quantized formats, as their bytes) is set, until the tensor is freed.
type cpuTensor struct {
	shape []int
	dtype tensor.DType
	a     *array.AF32
	h     []uint16
	q     []uint8
}

func (t *cpuTensor) Shape() []int        { return t.shape }
func (t *cpuTensor) DType() tensor.DType { return t.dtype }

// live returns t as a live cpuTensor.
func live(name string, t tensor.Tensor) (*cpuTensor, error) {
	ct, ok := t.(*cpuTensor)
	if !ok || ct == nil || (ct.a == nil && ct.h == nil && ct.q == nil) {
		return nil, fmt.Errorf("%s (%T) was not allocated by simdops.Accelerator, or has been freed", name, t)
	}
	return ct, nil
}

// host returns the storage of t, which must be a live F32 tensor allocated
// by an Accelerator.
func host(name string, t tensor.Tensor) (*array.AF32, error) {
	ct, err := live(name, t)
	if err != nil {
		return nil, err
	}
	if ct.a == nil {
		return nil, fmt.Errorf("%s is %v, but this operand must be F32", name, ct.dtype)
	}
	return ct.a, nil
}

// weights returns the values of a weight operand that may be 16-bit or
// 8-bit, widening such a tensor into scratch memory.  Call release when done with
// them.
func weights(name string, t tensor.Tensor) (vals []float32, release func(), err error) {
	ct, err := live(name, t)
	if err != nil {
		return nil, nil, err
	}
	if ct.a != nil {
		return ct.a.V, func() {}, nil
	}
	buf := getScratch(tensor.Size(ct.shape))
	ct.widen(*buf, 0)
	return *buf, func() { putScratch(buf) }, nil
}

// widen converts len(dst) of t's values, starting at element off, to
// float32.  t must be 16-bit, 8-bit or quantized; if it's quantized, off and
// len(dst) must be whole numbers of blocks.
func (t *cpuTensor) widen(dst []float32, off int) {
	if t.dtype.IsQuant() {
		values, bytes := t.dtype.Block()
		src := t.q[off/values*bytes : (off+len(dst))/values*bytes]
		switch t.dtype {
		case tensor.Q8_0:
			array.DecodeQ8_0(dst, src)
		case tensor.Q4_K:
			array.DecodeQ4_K(dst, src)
		case tensor.Q6_K:
			array.DecodeQ6_K(dst, src)
		case tensor.F8B128:
			array.DecodeF8B128(dst, src)
		}
		return
	}
	switch t.dtype {
	case tensor.F8E4M3:
		array.F8E4M3ToF32(dst, t.q[off:off+len(dst)])
	case tensor.BF16:
		array.BF16ToF32(dst, t.h[off:off+len(dst)])
	default:
		array.F16ToF32(dst, t.h[off:off+len(dst)])
	}
}

// hosts is host for several tensors at once; names and ts are parallel.
func hosts(names []string, ts ...tensor.Tensor) ([]*array.AF32, error) {
	out := make([]*array.AF32, len(ts))
	for i, t := range ts {
		a, err := host(names[i], t)
		if err != nil {
			return nil, err
		}
		out[i] = a
	}
	return out, nil
}

func (Accelerator) Alloc(shape ...int) (tensor.Tensor, error) {
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	shape = append([]int(nil), shape...)
	return &cpuTensor{shape: shape, dtype: tensor.F32, a: &array.AF32{
		V:     make([]float32, tensor.Size(shape)),
		Shape: shape,
	}}, nil
}

func (Accelerator) Alloc16(dtype tensor.DType, shape ...int) (tensor.Tensor, error) {
	if !dtype.Is16() {
		return nil, fmt.Errorf("Alloc16: %v isn't a 16-bit format", dtype)
	}
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	return &cpuTensor{
		shape: append([]int(nil), shape...),
		dtype: dtype,
		h:     make([]uint16, tensor.Size(shape)),
	}, nil
}

func (Accelerator) Alloc8(shape ...int) (tensor.Tensor, error) {
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	return &cpuTensor{
		shape: slices.Clone(shape),
		dtype: tensor.F8E4M3,
		q:     make([]uint8, tensor.Size(shape)),
	}, nil
}

func (Accelerator) AllocQuant(dtype tensor.DType, shape ...int) (tensor.Tensor, error) {
	n, err := dtype.QuantBytes(shape)
	if err != nil {
		return nil, fmt.Errorf("AllocQuant: %w", err)
	}
	return &cpuTensor{shape: slices.Clone(shape), dtype: dtype, q: make([]uint8, n)}, nil
}

func (Accelerator) Free(t tensor.Tensor) {
	if ct, ok := t.(*cpuTensor); ok {
		ct.a, ct.h, ct.q = nil, nil, nil
	}
}

func (Accelerator) Reshape(t tensor.Tensor, shape ...int) (tensor.Tensor, error) {
	ct, err := live("t", t)
	if err != nil {
		return nil, err
	}
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	if tensor.Size(shape) != tensor.Size(ct.shape) {
		return nil, fmt.Errorf("can't reshape %v to %v: they have different sizes", ct.shape, shape)
	}
	if ct.dtype.IsQuant() {
		if _, err := ct.dtype.QuantBytes(shape); err != nil {
			return nil, err
		}
	}
	out := &cpuTensor{shape: slices.Clone(shape), dtype: ct.dtype, h: ct.h, q: ct.q}
	if ct.a != nil {
		out.a = &array.AF32{V: ct.a.V, Shape: out.shape}
	}
	ct.a, ct.h, ct.q = nil, nil, nil
	return out, nil
}

func (Accelerator) Upload16(dst tensor.Tensor, src []uint16) error {
	d, err := live("dst", dst)
	if err != nil {
		return err
	}
	if d.h == nil {
		return fmt.Errorf("dst is %v, want a 16-bit format", d.dtype)
	}
	if len(src) != len(d.h) {
		return fmt.Errorf("src has %d elements, but dst has shape %v", len(src), d.shape)
	}
	copy(d.h, src)
	return nil
}

func (Accelerator) Upload8(dst tensor.Tensor, src []uint8) error {
	d, err := live("dst", dst)
	if err != nil {
		return err
	}
	if d.dtype != tensor.F8E4M3 {
		return fmt.Errorf("dst is %v, want an 8-bit format", d.dtype)
	}
	if len(src) != len(d.q) {
		return fmt.Errorf("src has %d elements, but dst has shape %v", len(src), d.shape)
	}
	copy(d.q, src)
	return nil
}

func (Accelerator) UploadQuant(dst tensor.Tensor, src []byte) error {
	d, err := live("dst", dst)
	if err != nil {
		return err
	}
	if !d.dtype.IsQuant() {
		return fmt.Errorf("dst is %v, want a block-quantized format", d.dtype)
	}
	if len(src) != len(d.q) {
		return fmt.Errorf("src has %d bytes, but dst, %v %v, takes %d", len(src), d.dtype, d.shape, len(d.q))
	}
	copy(d.q, src)
	return nil
}

func (Accelerator) Upload(dst tensor.Tensor, src *array.AF32) error {
	d, err := host("dst", dst)
	if err != nil {
		return err
	}
	if err := array.CheckShape("src", src, d.Shape...); err != nil {
		return err
	}
	copy(d.V, src.V)
	return nil
}

func (Accelerator) Download(dst *array.AF32, src tensor.Tensor) error {
	s, err := live("src", src)
	if err != nil {
		return err
	}
	if err := array.CheckShape("dst", dst, s.shape...); err != nil {
		return err
	}
	if s.a == nil {
		s.widen(dst.V, 0)
	} else {
		copy(dst.V, s.a.V)
	}
	return nil
}

func (Accelerator) Zero(t tensor.Tensor) error {
	a, err := host("t", t)
	if err != nil {
		return err
	}
	clear(a.V)
	return nil
}

func (Accelerator) Copy(dst, src tensor.Tensor) error {
	h, err := hosts([]string{"dst", "src"}, dst, src)
	if err != nil {
		return err
	}
	if err := tensor.CheckSameSize("dst", dst, "src", src); err != nil {
		return err
	}
	copy(h[0].V, h[1].V)
	return nil
}

func (Accelerator) Add(a, b, y tensor.Tensor) error {
	h, err := hosts([]string{"a", "b", "y"}, a, b, y)
	if err != nil {
		return err
	}
	if err := checkBroadcast(a, b, y); err != nil {
		return err
	}
	av, bv, yv := h[0].V, h[1].V, h[2].V
	forBroadcastRows(len(av), len(bv), func(off int) {
		ar, yr := av[off:off+len(bv)], yv[off:off+len(bv)]
		for i, v := range bv {
			yr[i] = ar[i] + v
		}
	})
	return nil
}

func (Accelerator) AddInto(dst, src tensor.Tensor) error {
	h, err := hosts([]string{"dst", "src"}, dst, src)
	if err != nil {
		return err
	}
	if err := tensor.CheckSameSize("dst", dst, "src", src); err != nil {
		return err
	}
	axpy(h[0].V, 1, h[1].V)
	return nil
}

func (Accelerator) ReLU(x, y tensor.Tensor) error {
	h, err := hosts([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	if err := checkSameShapes([]string{"x", "y"}, x, y); err != nil {
		return err
	}
	copy(h[1].V, h[0].V)
	reluActivation(h[1].V)
	return nil
}

func (Accelerator) ReLUBackprop(x, djdy, djdx tensor.Tensor) error {
	h, err := hosts([]string{"x", "djdy", "djdx"}, x, djdy, djdx)
	if err != nil {
		return err
	}
	if err := checkSameShapes([]string{"x", "djdy", "djdx"}, x, djdy, djdx); err != nil {
		return err
	}
	xv, gv, dv := h[0].V, h[1].V, h[2].V
	for i, v := range xv {
		if v > 0 {
			dv[i] += gv[i]
		}
	}
	return nil
}

// checkBroadcast validates the shapes for an elementwise op y = a op b with
// b broadcast: b's shape must be a suffix of a's, and y must have a's shape.
func checkBroadcast(a, b, y tensor.Tensor) error {
	if err := tensor.CheckSuffix("b", b, "a", a.Shape()); err != nil {
		return err
	}
	return tensor.CheckShape("y", y, a.Shape()...)
}

// forBroadcastRows calls f with the offset of each repetition of a broadcast
// operand of size nb within a tensor of size n.
func forBroadcastRows(n, nb int, f func(off int)) {
	if nb == 0 {
		return
	}
	for off := 0; off < n; off += nb {
		f(off)
	}
}

func checkSameShapes(names []string, ts ...tensor.Tensor) error {
	for i := 1; i < len(ts); i++ {
		if err := tensor.CheckShape(names[i], ts[i], ts[0].Shape()...); err != nil {
			return err
		}
	}
	return nil
}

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

func (Accelerator) Dense(w, x, b, y tensor.Tensor) error {
	h, err := hosts([]string{"x", "b", "y"}, x, b, y)
	if err != nil {
		return err
	}
	wv, release, err := weights("w", w)
	if err != nil {
		return err
	}
	defer release()
	batchSize, inputSize, outputSize, err := tensor.DenseShapes(w, x, "x")
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, outputSize); err != nil {
		return err
	}
	if err := tensor.CheckBatchShape("y", y, x, outputSize); err != nil {
		return err
	}
	xv, bv, yv := h[0].V, h[1].V, h[2].V

	for k := 0; k < batchSize; k++ {
		xRow := xv[k*inputSize : k*inputSize+inputSize]
		yRow := yv[k*outputSize : k*outputSize+outputSize]
		for i := range yRow {
			yRow[i] = denseDot2SIMD(wv[i*inputSize:i*inputSize+inputSize], xRow) + bv[i]
		}
	}
	return nil
}

func (Accelerator) BackpropDjdw(x, djdy, djdw tensor.Tensor) error {
	h, err := hosts([]string{"x", "djdy", "djdw"}, x, djdy, djdw)
	if err != nil {
		return err
	}
	batchSize, inputSize, outputSize, err := tensor.DenseShapes(djdw, x, "x")
	if err != nil {
		return err
	}
	if err := tensor.CheckBatchShape("djdy", djdy, x, outputSize); err != nil {
		return err
	}
	xv, gv, dv := h[0].V, h[1].V, h[2].V

	// Each djdw[i, j] is a dot product over the batch, so transpose djdy and
	// x to make the batch index the contiguous one in both.
	gTBuf := getScratch(outputSize * batchSize)
	defer putScratch(gTBuf)
	gT := *gTBuf
	transposeMul(gT, gv, nil, batchSize, outputSize)

	xTBuf := getScratch(inputSize * batchSize)
	defer putScratch(xTBuf)
	xT := *xTBuf
	transposeMul(xT, xv, nil, batchSize, inputSize)

	for i := 0; i < outputSize; i++ {
		gRow := gT[i*batchSize : i*batchSize+batchSize]
		dRow := dv[i*inputSize : i*inputSize+inputSize]
		for j := range dRow {
			dRow[j] += denseDot2SIMD(gRow, xT[j*batchSize:j*batchSize+batchSize])
		}
	}
	return nil
}

func (Accelerator) BackpropDjdb(djdy, djdb tensor.Tensor) error {
	h, err := hosts([]string{"djdy", "djdb"}, djdy, djdb)
	if err != nil {
		return err
	}
	rows, outputSize, err := biasShapes(djdy, djdb)
	if err != nil {
		return err
	}
	gv, out := h[0].V, h[1].V

	// Sum the rows of djdy.  Walking row by row keeps every access
	// contiguous, so no transpose is needed.
	for k := 0; k < rows; k++ {
		axpy(out, 1, gv[k*outputSize:k*outputSize+outputSize])
	}
	return nil
}

// biasShapes validates the shapes for BackpropDjdb, returning djdy's shape
// as a (rows, outputSize) matrix, where outputSize is djdb's size.
func biasShapes(djdy, djdb tensor.Tensor) (rows, outputSize int, err error) {
	if err := tensor.CheckSuffix("djdb", djdb, "djdy", djdy.Shape()); err != nil {
		return 0, 0, err
	}
	outputSize = tensor.Size(djdb.Shape())
	if outputSize == 0 {
		return 0, 0, nil
	}
	return tensor.Size(djdy.Shape()) / outputSize, outputSize, nil
}

func (Accelerator) BackpropDjdx(djdy, w, djdx tensor.Tensor) error {
	h, err := hosts([]string{"djdy", "djdx"}, djdy, djdx)
	if err != nil {
		return err
	}
	wv, release, err := weights("w", w)
	if err != nil {
		return err
	}
	defer release()
	batchSize, inputSize, outputSize, err := tensor.DenseShapes(w, djdx, "djdx")
	if err != nil {
		return err
	}
	if err := tensor.CheckBatchShape("djdy", djdy, djdx, outputSize); err != nil {
		return err
	}
	gv, dv := h[0].V, h[1].V

	// Each djdx[k, j] is a dot product over the outputs, so transpose w to
	// make the output index the contiguous one.
	wTBuf := getScratch(inputSize * outputSize)
	defer putScratch(wTBuf)
	wT := *wTBuf
	transposeMul(wT, wv, nil, outputSize, inputSize)

	for k := 0; k < batchSize; k++ {
		gRow := gv[k*outputSize : k*outputSize+outputSize]
		dRow := dv[k*inputSize : k*inputSize+inputSize]
		for j := range dRow {
			dRow[j] += denseDot2SIMD(gRow, wT[j*outputSize:j*outputSize+outputSize])
		}
	}
	return nil
}

func (Accelerator) SparseCategoricalCrossEntropyLossGradient(y, a, djda tensor.Tensor) error {
	h, err := hosts([]string{"y", "a", "djda"}, y, a, djda)
	if err != nil {
		return err
	}
	batchSize, numClasses, err := crossEntropyShapes(y, a, djda)
	if err != nil {
		return err
	}
	yv, av, dv := h[0].V, h[1].V, h[2].V

	// ref https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/
	for k := 0; k < batchSize; k++ {
		aRow := av[k*numClasses : k*numClasses+numClasses]
		dRow := dv[k*numClasses : k*numClasses+numClasses]

		// For stability, use softmax(v) = softmax(v - max(v)).
		maxa := math32.Inf(-1)
		for _, v := range aRow {
			maxa = max(maxa, v)
		}
		var sum float32
		for _, v := range aRow {
			sum += math32.Exp(v - maxa)
		}
		for i, v := range aRow {
			// Clamp softmax to keep the loss finite, matching the host-side
			// loss functions.  https://stackoverflow.com/a/70608107
			softmax := min(max(math32.Exp(v-maxa)/sum, 1e-7), 1-1e-7)
			if yv[k] == float32(i) {
				softmax -= 1
			}
			dRow[i] = softmax / float32(batchSize)
		}
	}
	return nil
}

// crossEntropyShapes validates the shapes for
// SparseCategoricalCrossEntropyLossGradient.
func crossEntropyShapes(y, a, djda tensor.Tensor) (batchSize, numClasses int, err error) {
	if err := tensor.CheckRank("a", a, 2); err != nil {
		return 0, 0, err
	}
	batchSize, numClasses = a.Shape()[0], a.Shape()[1]
	if err := tensor.CheckShape("y", y, batchSize); err != nil {
		return 0, 0, err
	}
	if err := tensor.CheckShape("djda", djda, batchSize, numClasses); err != nil {
		return 0, 0, err
	}
	return batchSize, numClasses, nil
}

func (Accelerator) AdamUpdate(p, g, m, v tensor.Tensor, alphaT, beta1, beta2, epsilon float32) error {
	h, err := hosts([]string{"p", "g", "m", "v"}, p, g, m, v)
	if err != nil {
		return err
	}
	if err := checkSameShapes([]string{"p", "g", "m", "v"}, p, g, m, v); err != nil {
		return err
	}
	pv, gv, mv, vv := h[0].V, h[1].V, h[2].V, h[3].V
	for i := range pv {
		mv[i] = beta1*mv[i] + (1-beta1)*gv[i]
		vv[i] = beta2*vv[i] + (1-beta2)*gv[i]*gv[i]
		pv[i] -= alphaT * mv[i] / (math32.Sqrt(vv[i]) + epsilon)
	}
	return nil
}
