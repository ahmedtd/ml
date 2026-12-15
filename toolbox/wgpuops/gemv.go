package wgpuops

import "github.com/ahmedtd/ml/toolbox/tensor"

// Dense with only a few rows of x, as when a language model generates a
// token at a time, is a matrix-vector product, which is limited by reading
// w. The tiled kernel computes 16x16 tiles of the output, so with one row of
// x, 15 of every 16 threads would do nothing. gemvWGSL instead has 32 threads
// share each output feature, reading its row of w together, which keeps the
// GPU's memory busy.

// gemvMaxRows is the most rows of x that gemvWGSL handles, which is the size
// of its per-thread accumulator array.
const gemvMaxRows = 4

// gemvRowsPerWorkgroup is the number of output features of each workgroup of
// gemvWGSL: 8 groups of 32 threads.
const gemvRowsPerWorkgroup = 8

const gemvWGSL = `
struct Params {
    B: u32,
    I: u32,
    O: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> a: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// partial[t][b] is thread t's part of its feature's sum for row b of x.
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
    let o = (wid.x + wid.y * nwg.x) * 8u + lid.x / 32u;

    var acc = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    if (o < O) {
        let base = o * I;
        // Four features of the row at a time, then the rest.
        let I4 = I & ~3u;
        for (var i = lane * 4u; i < I4; i = i + 128u) {
            let w0 = w[base + i];
            let w1 = w[base + i + 1u];
            let w2 = w[base + i + 2u];
            let w3 = w[base + i + 3u];
            for (var b = 0u; b < B; b = b + 1u) {
                let xi = b * I + i;
                acc[b] = acc[b] + x[xi] * w0 + x[xi + 1u] * w1 + x[xi + 2u] * w2 + x[xi + 3u] * w3;
            }
        }
        for (var i = I4 + lane; i < I; i = i + 32u) {
            let w0 = w[base + i];
            for (var b = 0u; b < B; b = b + 1u) {
                acc[b] = acc[b] + x[b * I + i] * w0;
            }
        }
    }
    for (var b = 0u; b < 4u; b = b + 1u) {
        partial[lid.x][b] = acc[b];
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
    if (lane == 0u && o < O) {
        for (var b = 0u; b < B; b = b + 1u) {
            a[b * O + o] = partial[lid.x][b] + bias[o];
        }
    }
}
`

var (
	gemvF16WGSL  = w16Variant(gemvWGSL, loadF16WGSL, gemvWReads...)
	gemvBF16WGSL = w16Variant(gemvWGSL, loadBF16WGSL, gemvWReads...)
	gemvF8WGSL   = w16Variant(gemvWGSL, loadF8E4M3WGSL, gemvWReads...)
)

// gemvWReads are the index expressions of gemvWGSL's reads of w.
var gemvWReads = []string{"base + i", "base + i + 1u", "base + i + 2u", "base + i + 3u"}

// gemv is Dense with at most gemvMaxRows rows of x, given the buffers of x,
// b and y.
func (acc *Accelerator) gemv(w tensor.Tensor, x, b, y *buffer, batchSize, inputSize, outputSize int) error {
	if batchSize*outputSize == 0 {
		return nil
	}
	wb, k, err := acc.weightBuffer("w", w, weightKernels{acc.gemvF32, acc.gemvF16, acc.gemvBF16, acc.gemvF8, acc.gemvQ})
	if err != nil {
		return err
	}
	rows := gemvRowsPerWorkgroup
	if w.DType().IsQuant() {
		rows = gemvQuantRowsPerWorkgroup
		if _, ok := gemvDecoders32[w.DType()]; ok {
			rows = gemvQuant32RowsPerWorkgroup
		}
	}
	g, err := acc.tiledGrid("gemv", ceilDiv(outputSize, rows), 1)
	if err != nil {
		// Too many workgroups for one dimension: use two.
		maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension)
		n := ceilDiv(outputSize, rows)
		g = grid{uint32(maxWG), uint32(ceilDiv(n, maxWG)), 1}
	}
	return acc.run(k, g, []*buffer{x, wb, b, y},
		[]uint32{uint32(batchSize), uint32(inputSize), uint32(outputSize)}, false)
}
