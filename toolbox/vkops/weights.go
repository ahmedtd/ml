package vkops

// Weights in 16-bit, 8-bit and block-quantized formats, the products that
// read them, and the cooperative matrix kernels.  See wgpuops's w16.go,
// quant.go, gemv.go and coopmat.go for their layouts and kernels.

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// f16Words is the number of u32s that hold n 16-bit values.
func f16Words(n int) int { return (n + 1) / 2 }

// Alloc16 allocates a zero-filled 16-bit tensor.
func (acc *Accelerator) Alloc16(dtype tensor.DType, shape ...int) (tensor.Tensor, error) {
	if !dtype.Is16() {
		return nil, fmt.Errorf("Alloc16: %v isn't a 16-bit format", dtype)
	}
	return acc.allocPacked(dtype, 2, shape)
}

// Alloc8 allocates a zero-filled F8E4M3 tensor.
func (acc *Accelerator) Alloc8(shape ...int) (tensor.Tensor, error) {
	return acc.allocPacked(tensor.F8E4M3, 4, shape)
}

// allocPacked allocates a zero-filled tensor with perWord elements in each
// u32.
func (acc *Accelerator) allocPacked(dtype tensor.DType, perWord int, shape []int) (tensor.Tensor, error) {
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	n := tensor.Size(shape)
	if err := acc.checkElementCount("tensor", n); err != nil {
		return nil, err
	}
	return acc.allocTensor("packed tensor", (n+perWord-1)/perWord, dtype, shape)
}

// AllocQuant allocates a zero-filled block-quantized tensor.
func (acc *Accelerator) AllocQuant(dtype tensor.DType, shape ...int) (tensor.Tensor, error) {
	n, err := dtype.QuantBytes(shape)
	if err != nil {
		return nil, fmt.Errorf("AllocQuant: %w", err)
	}
	if err := acc.checkElementCount("tensor", tensor.Size(shape)); err != nil {
		return nil, err
	}
	return acc.allocTensor("quantized tensor", (n+3)/4, dtype, shape)
}

// Upload16 copies raw 16-bit values into dst.
func (acc *Accelerator) Upload16(dst tensor.Tensor, src []uint16) error {
	d, err := acc.anyBuffer("dst", dst)
	if err != nil {
		return err
	}
	if !dst.DType().Is16() {
		return fmt.Errorf("dst is %v, want a 16-bit format", dst.DType())
	}
	if len(src) != tensor.Size(dst.Shape()) {
		return fmt.Errorf("src has %d elements, but dst has shape %v", len(src), dst.Shape())
	}
	if len(src) == 0 {
		return nil
	}
	return acc.write(d, 0, u16Bytes(src))
}

// Upload8 copies raw 8-bit values into dst.
func (acc *Accelerator) Upload8(dst tensor.Tensor, src []uint8) error {
	d, err := acc.anyBuffer("dst", dst)
	if err != nil {
		return err
	}
	if dst.DType() != tensor.F8E4M3 {
		return fmt.Errorf("dst is %v, want an 8-bit format", dst.DType())
	}
	if len(src) != tensor.Size(dst.Shape()) {
		return fmt.Errorf("src has %d elements, but dst has shape %v", len(src), dst.Shape())
	}
	if len(src) == 0 {
		return nil
	}
	return acc.write(d, 0, src)
}

// UploadQuant copies a block-quantized tensor's blocks into dst.
func (acc *Accelerator) UploadQuant(dst tensor.Tensor, src []byte) error {
	d, err := acc.anyBuffer("dst", dst)
	if err != nil {
		return err
	}
	if !dst.DType().IsQuant() {
		return fmt.Errorf("dst is %v, want a block-quantized format", dst.DType())
	}
	n, _ := dst.DType().QuantBytes(dst.Shape())
	if len(src) != n {
		return fmt.Errorf("src has %d bytes, but dst, %v %v, takes %d", len(src), dst.DType(), dst.Shape(), n)
	}
	if n == 0 {
		return nil
	}
	return acc.write(d, 0, src)
}

func u16Bytes(s []uint16) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*2)
}

// download16 is Download for a 16-bit src.
func (acc *Accelerator) download16(dst *array.AF32, s *buffer, dtype tensor.DType) error {
	words := make([]float32, f16Words(len(dst.V)))
	if err := acc.copyOut(words, s); err != nil {
		return err
	}
	bits := make([]uint16, 2*len(words))
	for i, w := range u32View(words) {
		bits[2*i], bits[2*i+1] = uint16(w), uint16(w>>16)
	}
	if dtype == tensor.BF16 {
		array.BF16ToF32(dst.V, bits[:len(dst.V)])
	} else {
		array.F16ToF32(dst.V, bits[:len(dst.V)])
	}
	return nil
}

// download8 is Download for an 8-bit src.
func (acc *Accelerator) download8(dst *array.AF32, s *buffer) error {
	words := make([]float32, (len(dst.V)+3)/4)
	if err := acc.copyOut(words, s); err != nil {
		return err
	}
	array.F8E4M3ToF32(dst.V, f32Bytes(words)[:len(dst.V)])
	return nil
}

// downloadQuant is Download for a block-quantized src.
func (acc *Accelerator) downloadQuant(dst *array.AF32, s *buffer, dtype tensor.DType) error {
	n, err := dtype.QuantBytes(dst.Shape)
	if err != nil {
		return err
	}
	words := make([]float32, (n+3)/4)
	if err := acc.copyOut(words, s); err != nil {
		return err
	}
	b := f32Bytes(words)[:n]
	switch dtype {
	case tensor.Q8_0:
		array.DecodeQ8_0(dst.V, b)
	case tensor.Q4_K:
		array.DecodeQ4_K(dst.V, b)
	case tensor.Q6_K:
		array.DecodeQ6_K(dst.V, b)
	case tensor.F8B128:
		array.DecodeF8B128(dst.V, b)
	}
	return nil
}

// quantKernels are a kernel's variants for each block-quantized format.
type quantKernels map[tensor.DType]*kernel

// weightKernels are the variants of a kernel for each format of its w
// operand.
type weightKernels struct {
	f32, f16, bf16, f8 *kernel
	quant              quantKernels
}

// weightBuffer returns the buffer of a weight operand that may be 16-bit,
// 8-bit or block-quantized, and which of ks reads it.
func (acc *Accelerator) weightBuffer(name string, t tensor.Tensor, ks weightKernels) (*buffer, *kernel, error) {
	b, err := acc.anyBuffer(name, t)
	if err != nil {
		return nil, nil, err
	}
	var k *kernel
	switch t.DType() {
	case tensor.F32:
		k = ks.f32
	case tensor.F16:
		k = ks.f16
	case tensor.BF16:
		k = ks.bf16
	case tensor.F8E4M3:
		k = ks.f8
	default:
		if t.DType().IsQuant() {
			k = ks.quant[t.DType()]
		}
	}
	if k == nil {
		return nil, nil, fmt.Errorf("%s is %v, which isn't supported here", name, t.DType())
	}
	return b, k, nil
}

// gemv is Dense with at most wgpuops.GemvMaxRows rows of x, given the
// buffers of x, b and y.
func (acc *Accelerator) gemv(w tensor.Tensor, x, b, y *buffer, batchSize, inputSize, outputSize int) error {
	if batchSize*outputSize == 0 {
		return nil
	}
	wb, k, err := acc.weightBuffer("w", w, weightKernels{acc.gemvF32, acc.gemvF16, acc.gemvBF16, acc.gemvF8, acc.gemvQ})
	if err != nil {
		return err
	}
	rows := wgpuops.GemvRowsPerWorkgroup
	if w.DType().IsQuant() {
		rows = wgpuops.GemvQuantRowsPerWorkgroup(w.DType())
	}
	g, err := acc.tiledGrid("gemv", ceilDiv(outputSize, rows), 1)
	if err != nil {
		// Too many workgroups for one dimension: use two.
		n := ceilDiv(outputSize, rows)
		g = grid{uint32(acc.maxWorkgroups), uint32(ceilDiv(n, acc.maxWorkgroups)), 1}
	}
	return acc.run(k, g, []*buffer{x, wb, b, y},
		[]uint32{uint32(batchSize), uint32(inputSize), uint32(outputSize)}, false)
}

// dequantized returns a buffer holding w, a block-quantized tensor, as a
// BF16 tensor, after recording its decoding.  ok is false if the device
// can't hold w in BF16 in one buffer.
func (acc *Accelerator) dequantized(w tensor.Tensor) (_ *buffer, ok bool, _ error) {
	n := tensor.Size(w.Shape())
	words := f16Words(n)
	if acc.checkBindingSize("dequantized w", words) != nil {
		return nil, false, nil
	}
	src, k, err := acc.weightBuffer("w", w, weightKernels{quant: acc.toBF16Q})
	if err != nil {
		return nil, false, err
	}
	dst, err := acc.grow(&acc.dequant, "dequantized w", words)
	if err != nil {
		return nil, false, err
	}
	return dst, true, acc.run(k, elementwiseGrid(words), []*buffer{src, dst}, []uint32{uint32(words), uint32(n)}, false)
}

// dequantizedF32 is dequantized, decoding w to float32 instead: for F8B128,
// whose float32 scales BF16 would round.
func (acc *Accelerator) dequantizedF32(w tensor.Tensor) (_ *buffer, ok bool, _ error) {
	n := tensor.Size(w.Shape())
	if acc.checkBindingSize("dequantized w", n) != nil {
		return nil, false, nil
	}
	src, k, err := acc.weightBuffer("w", w, weightKernels{quant: acc.toF32Q})
	if err != nil {
		return nil, false, err
	}
	dst, err := acc.grow(&acc.dequant32, "dequantized w", n)
	if err != nil {
		return nil, false, err
	}
	return dst, true, acc.run(k, elementwiseGrid(n), []*buffer{src, dst}, []uint32{uint32(n)}, false)
}

// coopMinRows is the fewest rows of output for which the cooperative matrix
// kernels are used.  See wgpuops.
const coopMinRows = 16

// coopKernels are the cooperative matrix kernels, and those that convert
// their operands.  They're nil if the device doesn't support them.
type coopKernels struct {
	dense, matmul, matmulTransB *kernel

	// softmax is the softmax of float32s, rounded to bfloat16.
	softmax *kernel

	// toBF16 convert from each format but BF16.
	toBF16 weightKernels

	// operands hold the converted operands of the last product, or of the
	// last attention (q, k and v), and grow as needed.
	operands [3]*buffer
}

// grow returns *b, after replacing it if it's smaller than the given number
// of words.
func (acc *Accelerator) grow(b **buffer, label string, words int) (*buffer, error) {
	if *b != nil && (*b).n >= words {
		return *b, nil
	}
	acc.freeGrown(b)
	n, err := acc.newBuffer(label, words)
	if err != nil {
		return nil, err
	}
	*b = n
	return n, nil
}

// freeGrown releases *b, a buffer from grow, if there is one, once the
// commands recorded so far are done with it.
func (acc *Accelerator) freeGrown(b **buffer) {
	if *b == nil {
		return
	}
	acc.evict((*b).id)
	acc.release(*b)
	*b = nil
}

// SetBF16 sets whether Dense, MatMul and Attention may round their operands
// to bfloat16, as PyTorch's autocast does, where the device has cooperative
// matrices (see DeviceInfo).  The sums, and results, are still float32.  It's
// off at first.  See wgpuops.Accelerator.SetBF16.
//
// It reports whether the setting has any effect: if the device doesn't have
// the hardware, everything stays float32.
func (acc *Accelerator) SetBF16(on bool) bool {
	acc.bf16 = on && acc.coop.matmul != nil
	if !acc.bf16 {
		for _, b := range acc.grown() {
			acc.freeGrown(b)
		}
	}
	return acc.coop.matmul != nil
}

// useCoop reports whether a product with the given number of output rows
// should use the cooperative matrix kernels.
func (acc *Accelerator) useCoop(rows int) bool {
	return acc.bf16 && rows >= coopMinRows
}

// bf16Operand returns a buffer with t's elements in bfloat16: t's own, or
// operand buffer i, after recording the conversion into it.
func (acc *Accelerator) bf16Operand(i int, name string, t tensor.Tensor) (*buffer, error) {
	if t.DType() == tensor.BF16 {
		return acc.anyBuffer(name, t)
	}
	src, k, err := acc.weightBuffer(name, t, acc.coop.toBF16)
	if err != nil {
		return nil, err
	}
	size := tensor.Size(t.Shape())
	words := f16Words(size)
	dst, err := acc.grow(&acc.coop.operands[i], "bf16 operand", words)
	if err != nil {
		return nil, err
	}
	return dst, acc.run(k, elementwiseGrid(words), []*buffer{src, dst}, []uint32{uint32(words), uint32(size)}, false)
}

// bf16Operands is bf16Operand for both operands.
func (acc *Accelerator) bf16Operands(aName string, a tensor.Tensor, bName string, b tensor.Tensor) ([]*buffer, error) {
	ab, err := acc.bf16Operand(0, aName, a)
	if err != nil {
		return nil, err
	}
	bb, err := acc.bf16Operand(1, bName, b)
	if err != nil {
		return nil, err
	}
	return []*buffer{ab, bb}, nil
}

// denseCoop is Dense on the cooperative matrix kernels.
func (acc *Accelerator) denseCoop(w, x tensor.Tensor, b, y *buffer, batchSize, inputSize, outputSize int) error {
	if batchSize*outputSize == 0 {
		return nil
	}
	bufs, err := acc.bf16Operands("x", x, "w", w)
	if err != nil {
		return err
	}
	return acc.runTiled(acc.coop.dense, batchSize*outputSize,
		ceilDiv(outputSize, coopTileSize), ceilDiv(batchSize, coopTileSize), append(bufs, b, y),
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// matMulCoop is MatMul on the cooperative matrix kernels.
func (acc *Accelerator) matMulCoop(a, b tensor.Tensor, y *buffer, g matmul.Geometry) error {
	k := acc.coop.matmul
	if g.TransB {
		k = acc.coop.matmulTransB
	}
	wgX, wgY := ceilDiv(g.N, coopTileSize), ceilDiv(g.M, coopTileSize)
	if err := acc.checkTiles(k.label, wgX, wgY, g.Batch); err != nil {
		return err
	}
	bufs, err := acc.bf16Operands("a", a, "b", b)
	if err != nil {
		return err
	}
	return acc.run(k, grid{uint32(wgX), uint32(wgY), uint32(g.Batch)}, append(bufs, y),
		[]uint32{uint32(g.M), uint32(g.K), uint32(g.N), math.Float32bits(g.EffectiveScale()),
			uint32(g.M * g.K), 0, uint32(g.K), uint32(g.M * g.N), 0}, false)
}
