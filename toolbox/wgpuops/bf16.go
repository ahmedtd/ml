package wgpuops

import "github.com/gogpu/wgpu"

// The kernels that round to bfloat16, for backends whose cooperative
// matrices multiply bfloat16s (vkops): Kernels lists them, marked Coop, but
// wgpuops doesn't use them.  WebGPU has no cooperative matrices.  (toBF16WGSL's
// variants for block-quantized formats are an exception: Dense uses them; see
// dequantized.)

// toBF16WGSL rounds w to bfloat16 (to nearest even), packed as a BF16 tensor
// is.  Element i of y holds elements 2i and 2i+1 of w.
var toBF16WGSL = bf16WGSL + elementwiseWGSL(
	[]string{"read> w: array<f32>", "read_write> y: array<u32>"},
	"    size: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
	`        let j = 2u * i;
        var hi = 0u;
        if (j + 1u < params.size) {
            hi = bf16(w[j + 1u]);
        }
        y[i] = bf16(w[j]) | (hi << 16u);`)

// bf16WGSL defines bf16, which rounds to bfloat16, to nearest even.
const bf16WGSL = `
fn bf16(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    // Rounding could carry a NaN's bits out of its exponent.
    return select((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u, 0x7fc0u, (u & 0x7fffffffu) > 0x7f800000u);
}
`

// softmaxBF16WGSL is softmaxWGSL with y in bfloat16.  Each of y's rows starts
// on a multiple of 8 elements, so that the products can load 16-byte vectors.
var softmaxBF16WGSL = bf16WGSL + rowKernelWGSL(
	[]string{"read> x: array<f32>", "read_write> y: array<u32>"},
	`        var m = -3.4028234e38;
        for (var i = lid; i < n; i = i + 256u) {
            m = max(m, x[base + i]);
        }
        m = reduceMax(m, lid);
        var s = 0.0;
        for (var i = lid; i < n; i = i + 256u) {
            s = s + exp(x[base + i] - m);
        }
        let inv = 1.0 / reduceSum(s, lid);
        let words = (n + 1u) / 2u;
        let yBase = r * ((n + 7u) / 8u * 4u);
        for (var i = lid; i < words; i = i + 256u) {
            let j = base + 2u * i;
            var hi = 0u;
            if (2u * i + 1u < n) {
                hi = bf16(exp(x[j + 1u] - m) * inv);
            }
            y[yBase + i] = bf16(exp(x[j] - m) * inv) | (hi << 16u);
        }`)

// grow returns *b, after replacing it if it's smaller than the given number of
// words.
func (acc *Accelerator) grow(b **buffer, label string, words int) (*buffer, error) {
	if *b != nil && (*b).n >= words {
		return *b, nil
	}
	if err := acc.freeGrown(b); err != nil {
		return nil, err
	}
	n, err := acc.newBuffer(label, words, wgpu.BufferUsageStorage)
	if err != nil {
		return nil, err
	}
	*b = n
	return n, nil
}

// freeGrown releases *b, a buffer from grow, if there is one.
func (acc *Accelerator) freeGrown(b **buffer) error {
	if *b == nil {
		return nil
	}
	if err := acc.sync(); err != nil {
		return err
	}
	acc.evict((*b).id)
	(*b).buf.Release()
	*b = nil
	return nil
}
