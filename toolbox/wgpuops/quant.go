package wgpuops

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// Block-quantized tensors (Q8_0, Q4_K and Q6_K) hold their blocks' bytes as
// a GGUF file does, four to a u32.  Kernels decode each value they read
// from its block (see the load*WGSL functions), so they get a variant per
// format as 16-bit tensors do.  A block's bytes needn't be word-aligned
// (Q8_0's are 34 bytes, Q6_K's 210), but its f16 scales are at even
// offsets, so each is within a word.

// quantWGSL reads bytes and halves of w, for the load*WGSL functions below.
const quantWGSL = `
fn wByte(k: u32) -> u32 {
    return (w[k >> 2u] >> (8u * (k & 3u))) & 0xffu;
}

// wHalf reads the f16 at byte k of w, which must be even.
fn wHalf(k: u32) -> f32 {
    return unpack2x16float(w[k >> 2u] >> (8u * (k & 2u))).x;
}

// wInt8 reads byte k of w as a signed integer.
fn wInt8(k: u32) -> f32 {
    return f32(bitcast<i32>(wByte(k) << 24u) >> 24u);
}
`

// loadQ8_0WGSL reads element j of a Q8_0 tensor: blocks of 32 values, a
// scale d (f16) and 32 int8s.  See array.DecodeQ8_0.
const loadQ8_0WGSL = quantWGSL + `
fn loadW(j: u32) -> f32 {
    let b = (j >> 5u) * 34u;
    return wHalf(b) * wInt8(b + 2u + (j & 31u));
}
`

// loadQ4_KWGSL reads element j of a Q4_K tensor: blocks of 256 values, in
// 8 sub-blocks of 32 with 6-bit scales and mins.  See array.DecodeQ4_K.
const loadQ4_KWGSL = quantWGSL + `
fn loadW(j: u32) -> f32 {
    let b = (j >> 8u) * 144u;
    let l = j & 255u;
    // Each 32 bytes of nibbles hold two sub-blocks, s and s + 1, of 64
    // values: the low nibbles, then the high.
    let g = l >> 6u;
    let hi = (l >> 5u) & 1u;
    let s = 2u * g + hi;
    var sc: u32;
    var m: u32;
    if (s < 4u) {
        sc = wByte(b + 4u + s) & 63u;
        m = wByte(b + 8u + s) & 63u;
    } else {
        let lo = wByte(b + 8u + s);
        sc = (lo & 0xfu) | ((wByte(b + s) >> 6u) << 4u);
        m = (lo >> 4u) | ((wByte(b + 4u + s) >> 6u) << 4u);
    }
    let q = (wByte(b + 16u + 32u * g + (l & 31u)) >> (4u * hi)) & 0xfu;
    return wHalf(b) * f32(sc) * f32(q) - wHalf(b + 2u) * f32(m);
}
`

// loadQ6_KWGSL reads element j of a Q6_K tensor: blocks of 256 values, in
// halves of 128 whose 6-bit values are split into 4 low bits and 2 high
// bits, with an int8 scale per 16 values.  See array.DecodeQ6_K.
const loadQ6_KWGSL = quantWGSL + `
fn loadW(j: u32) -> f32 {
    let b = (j >> 8u) * 210u;
    let l = j & 255u;
    let h = l >> 7u;
    let quarter = (l >> 5u) & 3u;
    let ll = l & 31u;
    let lo = (wByte(b + 64u * h + 32u * (quarter & 1u) + ll) >> (4u * (quarter >> 1u))) & 0xfu;
    let hi = (wByte(b + 128u + 32u * h + ll) >> (2u * quarter)) & 3u;
    let q = f32(i32(lo | (hi << 4u)) - 32);
    return wHalf(b + 208u) * wInt8(b + 192u + 8u * h + 2u * quarter + (ll >> 4u)) * q;
}
`

// gemvQuantRowsPerWorkgroup is the number of output features of each
// workgroup of gemvQuantWGSL: 8 groups of 32 threads, each computing 4.
const gemvQuantRowsPerWorkgroup = 32

// gemvQuantWGSL is gemvWGSL for a block-quantized w.  Decoding each value
// on its own, as loadW does, would decode its block's scales again for
// each, which makes the kernel compute-bound.  Instead each thread decodes
// 8 consecutive values at a time, which share their scales, with decode8,
// which the format's variant defines: group g of 8 values of the row whose
// first element is j0.  I is a whole number of blocks, so of groups.
//
// And each 32 threads compute 4 features, so that each read of x serves 4
// rows of w: otherwise x would be read from the cache far more than w from
// memory.  x is read as vec4s, which I, a multiple of 8, allows.
const gemvQuantWGSL = `
struct Params {
    B: u32,
    I: u32,
    O: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> a: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
` + quantWGSL + `
// wWord reads the 4 bytes of w from byte k, which must be even.
fn wWord(k: u32) -> u32 {
    let i = k >> 2u;
    let sh = 8u * (k & 2u);
    // Shifting by 32 - sh in two steps gives 0 for sh = 0.
    return (w[i] >> sh) | ((w[i + 1u] << 1u) << (31u - sh));
}

// ibytes splits a word into its bytes, as signed integers, the first in x.
fn ibytes(u: u32) -> vec4<f32> {
    return vec4<f32>(bitcast<vec4<i32>>(vec4<u32>(u) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}

// Group is 8 values of w, a then b, each times d, less m.
struct Group {
    a: vec4<f32>,
    b: vec4<f32>,
    d: f32,
    m: f32,
}

// dot8 is the dot product of v's values with x's from x4 (in vec4s).
fn dot8(v: Group, x4: u32) -> f32 {
    let xa = x[x4];
    let xb = x[x4 + 1u];
    return v.d * (dot(xa, v.a) + dot(xb, v.b)) - v.m * dot(xa + xb, vec4<f32>(1.0));
}

// partial[t][b] is thread t's part of a feature's sum for row b of x.
var<workgroup> partial: array<array<f32, 4>, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let B = params.B;
    let I = params.I;
    let O = params.O;
    let lane = lid.x % 32u;
    // The threads compute features o0 to o0 + 3.  Those past O compute
    // O - 1's again, but don't write it.
    let o0 = ((wid.x + wid.y * nwg.x) * 8u + lid.x / 32u) * 4u;
    let j0 = min(o0, O - 1u) * I;
    let j1 = min(o0 + 1u, O - 1u) * I;
    let j2 = min(o0 + 2u, O - 1u) * I;
    let j3 = min(o0 + 3u, O - 1u) * I;

    // acc[r][b] is the thread's part of feature o0 + r's sum for row b of x.
    var acc: array<array<f32, 4>, 4>;
    if (o0 < O) {
        let G = I / 8u;
        for (var g = lane; g < G; g = g + 32u) {
            let v0 = decode8(j0, g);
            let v1 = decode8(j1, g);
            let v2 = decode8(j2, g);
            let v3 = decode8(j3, g);
            for (var b = 0u; b < B; b = b + 1u) {
                let x4 = (b * I + 8u * g) / 4u;
                acc[0][b] = acc[0][b] + dot8(v0, x4);
                acc[1][b] = acc[1][b] + dot8(v1, x4);
                acc[2][b] = acc[2][b] + dot8(v2, x4);
                acc[3][b] = acc[3][b] + dot8(v3, x4);
            }
        }
    }
    for (var r = 0u; r < 4u; r = r + 1u) {
        for (var b = 0u; b < 4u; b = b + 1u) {
            partial[lid.x][b] = acc[r][b];
        }
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
            if (lane < s) {
                for (var b = 0u; b < 4u; b = b + 1u) {
                    partial[lid.x][b] = partial[lid.x][b] + partial[lid.x + s][b];
                }
            }
            workgroupBarrier();
        }
        let o = o0 + r;
        if (lane == 0u && o < O) {
            for (var b = 0u; b < B; b = b + 1u) {
                a[b * O + o] = partial[lid.x][b] + bias[o];
            }
        }
        workgroupBarrier();
    }
}
`

// The decode8 functions of gemvQuantWGSL, by format.  Each decodes as its
// loadW does, but leaves the scales to multiply the sums.
var gemvDecoders = map[tensor.DType]string{
	// A group is a quarter of a block.
	tensor.Q8_0: `
fn decode8(j0: u32, g: u32) -> Group {
    let b = ((j0 >> 5u) + (g >> 2u)) * 34u;
    let k = b + 2u + 8u * (g & 3u);
    return Group(ibytes(wWord(k)), ibytes(wWord(k + 4u)), wHalf(b), 0.0);
}
`,
	// A group is 8 values of a sub-block of 32, s of the block's 8, t of
	// the block's 32 groups.
	tensor.Q4_K: `
fn decode8(j0: u32, g: u32) -> Group {
    // b, the block's first word, is a multiple of 4.
    let b = ((j0 >> 8u) + (g >> 5u)) * 36u;
    let t = g & 31u;
    let s = t >> 2u;
    // The scales are bytes 4 to 15.
    let w0 = w[b + 1u];
    let w1 = w[b + 2u];
    var sc: u32;
    var m: u32;
    if (s < 4u) {
        sc = (w0 >> (8u * s)) & 63u;
        m = (w1 >> (8u * s)) & 63u;
    } else {
        let sh = 8u * (s - 4u);
        let lo = w[b + 3u] >> sh;
        sc = (lo & 0xfu) | (((w0 >> sh) >> 6u) & 3u) << 4u;
        m = ((lo >> 4u) & 0xfu) | (((w1 >> sh) >> 6u) & 3u) << 4u;
    }
    let dm = unpack2x16float(w[b]);
    let k = b + 4u + 8u * (s >> 1u) + 2u * (t & 3u);
    let sh = 4u * (s & 1u);
    let m4 = vec4<u32>(0xfu);
    let shifts = vec4<u32>(sh, sh + 8u, sh + 16u, sh + 24u);
    let q0 = vec4<f32>((vec4<u32>(w[k]) >> shifts) & m4);
    let q1 = vec4<f32>((vec4<u32>(w[k + 1u]) >> shifts) & m4);
    return Group(q0, q1, dm.x * f32(sc), dm.y * f32(m));
}
`,
	// A group is 8 values of a quarter of a half of a block, t of the
	// block's 32 groups, with one scale.
	tensor.Q6_K: `
fn decode8(j0: u32, g: u32) -> Group {
    let b = ((j0 >> 8u) + (g >> 5u)) * 210u;
    let t = g & 31u;
    let h = t >> 4u;
    let quarter = (t >> 2u) & 3u;
    let ll = 8u * (t & 3u);
    let d = wHalf(b + 208u) * wInt8(b + 192u + 8u * h + 2u * quarter + (ll >> 4u));
    let kl = b + 64u * h + 32u * (quarter & 1u) + ll;
    let kh = b + 128u + 32u * h + ll;
    let ls = 4u * (quarter >> 1u);
    let hs = 2u * quarter;
    let lsh = vec4<u32>(ls, ls + 8u, ls + 16u, ls + 24u);
    let hsh = vec4<u32>(hs, hs + 8u, hs + 16u, hs + 24u);
    let m4 = vec4<u32>(0xfu);
    let m2 = vec4<u32>(3u);
    let q0 = ((vec4<u32>(wWord(kl)) >> lsh) & m4) | (((vec4<u32>(wWord(kh)) >> hsh) & m2) << vec4<u32>(4u));
    let q1 = ((vec4<u32>(wWord(kl + 4u)) >> lsh) & m4) | (((vec4<u32>(wWord(kh + 4u)) >> hsh) & m2) << vec4<u32>(4u));
    return Group(vec4<f32>(q0) - 32.0, vec4<f32>(q1) - 32.0, d, 0.0);
}
`,
}

// quantLoads are the load*WGSL functions, by format.
var quantLoads = map[tensor.DType]string{
	tensor.Q8_0: loadQ8_0WGSL,
	tensor.Q4_K: loadQ4_KWGSL,
	tensor.Q6_K: loadQ6_KWGSL,
}

// quantKernels are a kernel's variants for each block-quantized format.
type quantKernels map[tensor.DType]*kernel

// newQuantKernels compiles a kernel's variants for each block-quantized
// format, as w16Variant makes them from its source, which reads w at the
// given index expressions.
func (acc *Accelerator) newQuantKernels(label, src string, reads []string, bindings ...gputypes.BufferBindingType) (quantKernels, error) {
	ks := quantKernels{}
	for dtype, load := range quantLoads {
		k, err := newKernel(acc.device, &wgpu.ShaderModuleDescriptor{
			Label: label + "-" + dtype.String(),
			WGSL:  w16Variant(src, load, reads...),
		}, bindings...)
		if err != nil {
			for _, k := range ks {
				k.release()
			}
			return nil, err
		}
		ks[dtype] = k
	}
	return ks, nil
}

// dequantized returns a buffer holding w, a block-quantized tensor, as a
// BF16 tensor, after recording its decoding.  The tiled kernels that read w
// would otherwise decode each element of w once per tile of x's rows, which
// costs more than the products.  Rounding to bfloat16 loses far less than
// the quantization did, and the cooperative matrix kernels round w so
// anyway.  ok is false if the device can't hold w in BF16 in one buffer.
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

// newGemvQuantKernels compiles gemvQuantWGSL for each block-quantized format.
func (acc *Accelerator) newGemvQuantKernels(bindings ...gputypes.BufferBindingType) (quantKernels, error) {
	ks := quantKernels{}
	for dtype, decode := range gemvDecoders {
		k, err := newKernel(acc.device, &wgpu.ShaderModuleDescriptor{
			Label: "gemv-" + dtype.String(),
			WGSL:  gemvQuantWGSL + decode,
		}, bindings...)
		if err != nil {
			for _, k := range ks {
				k.release()
			}
			return nil, err
		}
		ks[dtype] = k
	}
	return ks, nil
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
	b, err := acc.newBuffer("quantized tensor", (n+3)/4, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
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
	}
	return nil
}
