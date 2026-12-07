package wgpuops

import (
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/gogpu/wgpu"
)

// F16 tensors pack two half-precision values into each u32 of their buffer,
// the first in the low 16 bits, which is the order of a little-endian F16
// array.  Kernels read them with WGSL's built-in unpack2x16float, so the
// optional shader-f16 feature isn't needed.  The few operands that accept F16
// (see toolbox.Accelerator) get a second kernel, generated from the F32 one
// by f16Variant.

// f16Words is the number of u32s that hold n F16 values.
func f16Words(n int) int { return (n + 1) / 2 }

// loadWWGSL reads element j of a packed F16 array named w as an f32.
const loadWWGSL = `
fn loadW(j: u32) -> f32 {
    let p = unpack2x16float(w[j >> 1u]);
    return select(p.x, p.y, (j & 1u) == 1u);
}
`

// f16Variant turns the source of a kernel that reads an f32 storage array
// w into one that reads a packed F16 array instead: it changes w's
// declaration, adds loadW, and rewrites each read in reads (the text of w's
// index expressions) from w[e] to loadW(e).  It panics if the source doesn't
// contain what it expects, so that a change to the F32 kernel can't silently
// leave the F16 one stale.
func f16Variant(src string, reads ...string) string {
	const decl = "var<storage, read> w: array<f32>;"
	if strings.Count(src, decl) != 1 {
		panic(fmt.Sprintf("f16Variant: kernel doesn't declare %q exactly once", decl))
	}
	src = strings.Replace(src, decl, "var<storage, read> w: array<u32>;\n"+loadWWGSL, 1)
	for _, e := range reads {
		old := "w[" + e + "]"
		if !strings.Contains(src, old) {
			panic(fmt.Sprintf("f16Variant: kernel doesn't contain %q", old))
		}
		src = strings.ReplaceAll(src, old, "loadW("+e+")")
	}
	// A read of w that wasn't rewritten would now be a u32 where the kernel
	// expects an f32, which fails shader compilation in NewAccelerator.
	return src
}

var (
	denseF16WGSL     = f16Variant(denseWGSL, "wo * I + i")
	djdxF16WGSL      = f16Variant(djdxWGSL, "wo * I + wi")
	embeddingF16WGSL = f16Variant(embeddingWGSL, "u32(id) * params.D + i % params.D")
)

// AllocF16 allocates a zero-filled F16 tensor.
func (acc *Accelerator) AllocF16(shape ...int) (tensor.Tensor, error) {
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	n := tensor.Size(shape)
	if err := acc.checkElementCount("tensor", n); err != nil {
		return nil, err
	}
	b, err := acc.newBuffer("f16 tensor", f16Words(n), wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	enc, err := acc.encoder()
	if err != nil {
		b.buf.Release()
		return nil, err
	}
	enc.ClearBuffer(b.buf, 0, b.buf.Size())

	t := &gpuTensor{acc: acc, shape: append([]int(nil), shape...), dtype: tensor.F16, b: b}
	acc.tensors[b.id] = t
	return t, nil
}

// UploadF16 copies raw half-precision bits into dst.
func (acc *Accelerator) UploadF16(dst tensor.Tensor, src []uint16) error {
	d, err := acc.anyBuffer("dst", dst)
	if err != nil {
		return err
	}
	if dst.DType() != tensor.F16 {
		return fmt.Errorf("dst is %v, want F16", dst.DType())
	}
	if len(src) != tensor.Size(dst.Shape()) {
		return fmt.Errorf("src has %d elements, but dst has shape %v", len(src), dst.Shape())
	}
	if len(src) == 0 {
		return nil
	}
	if err := acc.flush(); err != nil {
		return err
	}
	// Queue writes must be a multiple of 4 bytes.
	words := make([]uint32, f16Words(len(src)))
	for i, h := range src {
		words[i/2] |= uint32(h) << (16 * (i % 2))
	}
	if err := acc.queue.WriteBuffer(d.buf, 0, u32Bytes(words)); err != nil {
		return fmt.Errorf("while writing dst buffer: %w", err)
	}
	return nil
}

// weightBuffer returns the buffer of a weight operand that may be F16, and
// which of the kernels f32 and f16 reads it.
func (acc *Accelerator) weightBuffer(name string, t tensor.Tensor, f32, f16 *kernel) (*buffer, *kernel, error) {
	b, err := acc.anyBuffer(name, t)
	if err != nil {
		return nil, nil, err
	}
	if t.DType() == tensor.F16 {
		return b, f16, nil
	}
	return b, f32, nil
}

// downloadF16 is Download for an F16 src.
func (acc *Accelerator) downloadF16(dst *array.AF32, s *buffer) error {
	words := make([]float32, f16Words(len(dst.V)))
	if err := acc.copyOut(words, s); err != nil {
		return err
	}
	bits := make([]uint16, 2*len(words))
	for i, w := range u32View(words) {
		bits[2*i], bits[2*i+1] = uint16(w), uint16(w>>16)
	}
	array.F16ToF32(dst.V, bits[:len(dst.V)])
	return nil
}
