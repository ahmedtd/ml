package wgpuops

import (
	"fmt"
	"strings"
	"unsafe"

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
//
// 8-bit tensors (F8E4M3) work the same way, with four values to a u32.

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

// loadF8E4M3WGSL reads element j of a packed F8E4M3 array named w as an f32.
// Shifted into place, its exponent and mantissa are those of a half whose
// exponent bias is 8 more, so it's that half times 2^8.  That's exact for
// subnormals too (a large part of a typical fp8 checkpoint), without
// relying on f32 subnormals, which a GPU may flush.  NaN has to be mapped.
const loadF8E4M3WGSL = `
fn loadW(j: u32) -> f32 {
    let b = (w[j >> 2u] >> (8u * (j & 3u))) & 0xffu;
    let em = b & 0x7fu;
    let h = ((b & 0x80u) << 8u) | select(em << 7u, 0x7e00u, em == 0x7fu);
    return unpack2x16float(h).x * 256.0;
}
`

// w16Variant turns the source of a kernel that reads an f32 storage array w
// into one that reads a packed 16-bit or 8-bit array instead, using load (one of the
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
	denseF8WGSL       = w16Variant(denseWGSL, loadF8E4M3WGSL, denseWRead)
	djdxF8WGSL        = w16Variant(djdxWGSL, loadF8E4M3WGSL, djdxWRead)
	embeddingF8WGSL   = w16Variant(embeddingWGSL, loadF8E4M3WGSL, embeddingWRead)
)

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
	b, err := acc.newBuffer("packed tensor", (n+perWord-1)/perWord, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	if err := acc.clearBuffer(b.buf); err != nil {
		b.buf.Release()
		return nil, err
	}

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
	// The packed layout is a little-endian 16-bit array's memory, so src's
	// bytes can be written as they are.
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

// u16Bytes reinterprets s as bytes.
func u16Bytes(s []uint16) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*2)
}

// weightKernels are the variants of a kernel for each format of its w
// operand.
type weightKernels struct {
	f32, f16, bf16, f8 *kernel
	quant              quantKernels
}

// weightBuffer returns the buffer of a weight operand that may be 16-bit
// or 8-bit, and which of ks reads it.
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
	case tensor.F8E4M3:
		return b, ks.f8, nil
	}
	if t.DType().IsQuant() {
		k := ks.quant[t.DType()]
		if k == nil {
			return nil, nil, fmt.Errorf("%s is %v, which isn't supported here", name, t.DType())
		}
		return b, k, nil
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

// download8 is Download for an 8-bit src.
func (acc *Accelerator) download8(dst *array.AF32, s *buffer) error {
	words := make([]float32, (len(dst.V)+3)/4)
	if err := acc.copyOut(words, s); err != nil {
		return err
	}
	array.F8E4M3ToF32(dst.V, f32Bytes(words)[:len(dst.V)])
	return nil
}
