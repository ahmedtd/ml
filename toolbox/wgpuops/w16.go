package wgpuops

import (
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/gogpu/wgpu"
)

// 16-bit tensors (F16 and BF16) pack two values into each u32 of their
// buffer, the first in the low 16 bits, which is the order of a
// little-endian 16-bit array.  Kernels unpack them to f32 themselves (F16
// with WGSL's built-in unpack2x16float, BF16 with a shift), so the optional
// shader-f16 feature isn't needed.  The few operands that accept 16-bit
// tensors (see toolbox.Accelerator) get a kernel per format, generated from
// the F32 one by w16Variant.

// f16Words is the number of u32s that hold n 16-bit values.
func f16Words(n int) int { return (n + 1) / 2 }

// loadF16WGSL reads element j of a packed F16 array named w as an f32.
const loadF16WGSL = `
fn loadW(j: u32) -> f32 {
    let p = unpack2x16float(w[j >> 1u]);
    return select(p.x, p.y, (j & 1u) == 1u);
}
`

// loadBF16WGSL reads element j of a packed BF16 array named w as an f32: a
// bfloat16 is the top half of a float32.
const loadBF16WGSL = `
fn loadW(j: u32) -> f32 {
    let u = w[j >> 1u];
    return bitcast<f32>(select(u << 16u, u & 0xffff0000u, (j & 1u) == 1u));
}
`

// w16Variant turns the source of a kernel that reads an f32 storage array w
// into one that reads a packed 16-bit array instead, using load (one of the
// load*WGSL functions): it changes w's declaration, adds loadW, and rewrites
// each read in reads (the text of w's index expressions) from w[e] to
// loadW(e).  It panics if the source doesn't contain what it expects, so
// that a change to the F32 kernel can't silently leave the 16-bit ones
// stale.
func w16Variant(src, load string, reads ...string) string {
	const decl = "var<storage, read> w: array<f32>;"
	if strings.Count(src, decl) != 1 {
		panic(fmt.Sprintf("w16Variant: kernel doesn't declare %q exactly once", decl))
	}
	src = strings.Replace(src, decl, "var<storage, read> w: array<u32>;\n"+load, 1)
	for _, e := range reads {
		old := "w[" + e + "]"
		if !strings.Contains(src, old) {
			panic(fmt.Sprintf("w16Variant: kernel doesn't contain %q", old))
		}
		src = strings.ReplaceAll(src, old, "loadW("+e+")")
	}
	// A read of w that wasn't rewritten would now be a u32 where the kernel
	// expects an f32, which fails shader compilation in NewAccelerator.
	return src
}

// The index expressions of w's reads in the kernels with 16-bit variants.
const (
	denseWRead     = "wo * I + i"
	djdxWRead      = "wo * I + wi"
	embeddingWRead = "u32(id) * params.D + i % params.D"
)

var (
	denseF16WGSL      = w16Variant(denseWGSL, loadF16WGSL, denseWRead)
	djdxF16WGSL       = w16Variant(djdxWGSL, loadF16WGSL, djdxWRead)
	embeddingF16WGSL  = w16Variant(embeddingWGSL, loadF16WGSL, embeddingWRead)
	denseBF16WGSL     = w16Variant(denseWGSL, loadBF16WGSL, denseWRead)
	djdxBF16WGSL      = w16Variant(djdxWGSL, loadBF16WGSL, djdxWRead)
	embeddingBF16WGSL = w16Variant(embeddingWGSL, loadBF16WGSL, embeddingWRead)
)

// Alloc16 allocates a zero-filled 16-bit tensor.
func (acc *Accelerator) Alloc16(dtype tensor.DType, shape ...int) (tensor.Tensor, error) {
	if !dtype.Is16() {
		return nil, fmt.Errorf("Alloc16: %v isn't a 16-bit format", dtype)
	}
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	n := tensor.Size(shape)
	if err := acc.checkElementCount("tensor", n); err != nil {
		return nil, err
	}
	b, err := acc.newBuffer("16-bit tensor", f16Words(n), wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	enc, err := acc.encoder()
	if err != nil {
		b.buf.Release()
		return nil, err
	}
	enc.ClearBuffer(b.buf, 0, b.buf.Size())

	t := &gpuTensor{acc: acc, shape: append([]int(nil), shape...), dtype: dtype, b: b}
	acc.tensors[b.id] = t
	return t, nil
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

// weightKernels are the variants of a kernel for each format of its w
// operand.
type weightKernels struct {
	f32, f16, bf16 *kernel
}

// weightBuffer returns the buffer of a weight operand that may be 16-bit,
// and which of ks reads it.
func (acc *Accelerator) weightBuffer(name string, t tensor.Tensor, ks weightKernels) (*buffer, *kernel, error) {
	b, err := acc.anyBuffer(name, t)
	if err != nil {
		return nil, nil, err
	}
	switch t.DType() {
	case tensor.F16:
		return b, ks.f16, nil
	case tensor.BF16:
		return b, ks.bf16, nil
	}
	return b, ks.f32, nil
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
