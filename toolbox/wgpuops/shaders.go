package wgpuops

import "fmt"

// tileSize is the edge length of the square output tiles computed by each
// workgroup of the dense, djdw, and djdx kernels.  Keep in sync with the
// @workgroup_size and the loop strides in those shaders.
const tileSize = 16

// The dense, djdw, and djdx kernels are all tiled matrix products: workgroup
// (wx, wy) computes a 16x16 tile of the output, walking the summed-over index
// in steps of 16.  At each step, every invocation loads one element of each
// input tile into workgroup memory, then all invocations accumulate from the
// shared tiles.
//
// Large grids: the number of row tiles (wy) can exceed the device's limit on
// workgroups per dispatch dimension, so tiledGrid may fold the rows over the
// y and z dimensions of the grid.  The kernels therefore compute their row
// tile index as ty = wid.y + wid.z * nwg.y, and must tolerate ty past the last
// row tile (the fold can overshoot), which the bounds checks already handle.
//
// The loads are arranged so that adjacent invocations (adjacent lid.x) read
// adjacent addresses, i.e. lid.x always walks the input's contiguous index.
// When that isn't the index the tile is read along, the element is stored
// into the tile column-wise; the tiles' rows are padded to 17 elements so
// those stores don't all land in the same memory bank.

// denseWGSL computes the linear part of a dense layer:
//
//	a[b, o] = sum_i x[b, i] * w[o, i] + bias[o]
//
// Shapes: x (B, I), w (O, I), bias (O), a (B, O).  Workgroup (wx, wy) computes
// a[16*wy .. 16*wy+16, 16*wx .. 16*wx+16].
//
// Dense uses it only for block-quantized w that it doesn't decode first (see
// denseQ); otherwise denseBigWGSL, which is much faster.
const denseWGSL = `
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

// xTile[bb][ii] = x[16*ty + bb, i0 + ii]
var<workgroup> xTile: array<array<f32, 17>, 16>;
// wTile[oo][ii] = w[16*wid.x + oo, i0 + ii]
var<workgroup> wTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Row tile index; see "Large grids" above denseWGSL.
    let ty = wid.y + wid.z * nwg.y;
    let B = params.B;
    let I = params.I;
    let O = params.O;

    var acc = 0.0;
    for (var i0 = 0u; i0 < I; i0 = i0 + 16u) {
        // x and w both have i contiguous, so lid.x walks i for both.
        let i = i0 + lid.x;

        let xb = ty * 16u + lid.y;
        var xv = 0.0;
        if (xb < B && i < I) {
            xv = x[xb * I + i];
        }
        xTile[lid.y][lid.x] = xv;

        let wo = wid.x * 16u + lid.y;
        var wv = 0.0;
        if (wo < O && i < I) {
            wv = w[wo * I + i];
        }
        wTile[lid.y][lid.x] = wv;

        workgroupBarrier();
        for (var ii = 0u; ii < 16u; ii = ii + 1u) {
            acc = acc + xTile[lid.y][ii] * wTile[lid.x][ii];
        }
        workgroupBarrier();
    }

    let b = ty * 16u + lid.y;
    let o = wid.x * 16u + lid.x;
    if (b < B && o < O) {
        a[b * O + o] = acc + bias[o];
    }
}
`

// djdwWGSL adds the gradient of the loss with respect to a dense layer's
// weights into djdw:
//
//	djdw[o, i] += sum_b djdy[b, o] * x[b, i]
//
// Shapes: x (B, I), djdy (B, O), djdw (O, I).  Workgroup (wx, wy) computes
// djdw[16*wy .. 16*wy+16, 16*wx .. 16*wx+16].
const djdwWGSL = `
struct Params {
    B: u32,
    I: u32,
    O: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> djdy: array<f32>;
@group(0) @binding(2) var<storage, read_write> djdw: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// gTile[oo][bb] = djdy[b0 + bb, 16*ty + oo]
var<workgroup> gTile: array<array<f32, 17>, 16>;
// xTile[ii][bb] = x[b0 + bb, 16*wid.x + ii]
var<workgroup> xTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Row tile index; see "Large grids" above denseWGSL.
    let ty = wid.y + wid.z * nwg.y;
    let B = params.B;
    let I = params.I;
    let O = params.O;

    var acc = 0.0;
    for (var b0 = 0u; b0 < B; b0 = b0 + 16u) {
        // The sum is over b, but x and djdy both have b as their outer
        // index.  lid.x walks their contiguous indices (i and o), and lid.y
        // walks b; the elements are stored transposed in the tiles.
        let b = b0 + lid.y;

        let go = ty * 16u + lid.x;
        var gv = 0.0;
        if (b < B && go < O) {
            gv = djdy[b * O + go];
        }
        gTile[lid.x][lid.y] = gv;

        let xi = wid.x * 16u + lid.x;
        var xv = 0.0;
        if (b < B && xi < I) {
            xv = x[b * I + xi];
        }
        xTile[lid.x][lid.y] = xv;

        workgroupBarrier();
        for (var bb = 0u; bb < 16u; bb = bb + 1u) {
            acc = acc + gTile[lid.y][bb] * xTile[lid.x][bb];
        }
        workgroupBarrier();
    }

    let o = ty * 16u + lid.y;
    let i = wid.x * 16u + lid.x;
    if (o < O && i < I) {
        djdw[o * I + i] = djdw[o * I + i] + acc;
    }
}
`

// djdxWGSL adds the gradient of the loss with respect to a dense layer's
// input into djdx:
//
//	djdx[b, i] += sum_o djdy[b, o] * w[o, i]
//
// Shapes: djdy (B, O), w (O, I), djdx (B, I).  Workgroup (wx, wy) computes
// djdx[16*wy .. 16*wy+16, 16*wx .. 16*wx+16].
const djdxWGSL = `
struct Params {
    B: u32,
    I: u32,
    O: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> djdy: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> djdx: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// gTile[bb][oo] = djdy[16*ty + bb, o0 + oo]
var<workgroup> gTile: array<array<f32, 17>, 16>;
// wTile[ii][oo] = w[o0 + oo, 16*wid.x + ii]
var<workgroup> wTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Row tile index; see "Large grids" above denseWGSL.
    let ty = wid.y + wid.z * nwg.y;
    let B = params.B;
    let I = params.I;
    let O = params.O;

    var acc = 0.0;
    for (var o0 = 0u; o0 < O; o0 = o0 + 16u) {
        // djdy has o contiguous, so lid.x walks o.
        let gb = ty * 16u + lid.y;
        let go = o0 + lid.x;
        var gv = 0.0;
        if (gb < B && go < O) {
            gv = djdy[gb * O + go];
        }
        gTile[lid.y][lid.x] = gv;

        // w has i contiguous, so lid.x walks i and lid.y walks o; the
        // elements are stored transposed in the tile.
        let wo = o0 + lid.y;
        let wi = wid.x * 16u + lid.x;
        var wv = 0.0;
        if (wo < O && wi < I) {
            wv = w[wo * I + wi];
        }
        wTile[lid.x][lid.y] = wv;

        workgroupBarrier();
        for (var oo = 0u; oo < 16u; oo = oo + 1u) {
            acc = acc + gTile[lid.y][oo] * wTile[lid.x][oo];
        }
        workgroupBarrier();
    }

    let b = ty * 16u + lid.y;
    let i = wid.x * 16u + lid.x;
    if (b < B && i < I) {
        djdx[b * I + i] = djdx[b * I + i] + acc;
    }
}
`

// colSumAccumulateWorkgroupSize is the number of invocations per workgroup
// for the colSumAccumulate kernel.  Keep in sync with colSumAccumulateWGSL.
const colSumAccumulateWorkgroupSize = 256

// colSumAccumulateMaxWorkgroups caps how many workgroups the colSumAccumulate
// kernel launches; larger problems are covered by the grid-stride loop.
const colSumAccumulateMaxWorkgroups = 1024

// colSumAccumulateWGSL computes out[c] += sum_r X[r, c] for (M, N) row-major
// X.  It is the second pass of a split sum (see split.go), so M is small.
//
// Each invocation sums one column, walking down the rows.  At every step,
// adjacent invocations read adjacent addresses, so the reads are coalesced.
// Invocations grid-stride over columns so that N may exceed the dispatch
// limit.
const colSumAccumulateWGSL = `
struct Params {
    M: u32,
    N: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let M = params.M;
    let N = params.N;
    let stride = nwg.x * 256u;
    for (var c = gid.x; c < N; c = c + stride) {
        var acc = 0.0;
        for (var r = 0u; r < M; r = r + 1u) {
            acc = acc + X[r * N + c];
        }
        out[c] = out[c] + acc;
    }
}
`

// colSumPartialWGSL computes partial column sums of (M, N) row-major X:
//
//	partial[s, c] = sum over rows r in split s of X[r, c]
//
// where split s is rows [s*splitRows, (s+1)*splitRows).  colSumAccumulateWGSL
// alone runs one invocation per column, which leaves the GPU idle when there
// are few columns and many rows (a bias gradient over every pixel of a batch
// of images); this kernel also spreads the rows over workgroups, and
// colSumAccumulateWGSL then reduces the (splits, N) partial sums.
//
// Workgroup (wx, s) covers columns 16*wx .. 16*wx+16 of split s.  Within it,
// lid.x walks columns (so adjacent invocations read adjacent addresses) and
// the 16 lid.y lanes stride through the split's rows; the lanes' sums are
// then added up in workgroup memory.
const colSumPartialWGSL = `
struct Params {
    M: u32,
    N: u32,
    splitRows: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> sums: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let M = params.M;
    let N = params.N;
    let c = wid.x * 16u + lid.x;
    let s = wid.y;
    let rEnd = min(M, (s + 1u) * params.splitRows);

    var acc = 0.0;
    if (c < N) {
        for (var r = s * params.splitRows + lid.y; r < rEnd; r = r + 16u) {
            acc = acc + X[r * N + c];
        }
    }
    sums[lid.y][lid.x] = acc;

    workgroupBarrier();
    if (lid.y == 0u && c < N) {
        var total = 0.0;
        for (var i = 0u; i < 16u; i = i + 1u) {
            total = total + sums[i][lid.x];
        }
        partial[s * N + c] = total;
    }
}
`

// elementwiseWorkgroupSize is the number of invocations per workgroup for
// the elementwise kernels.  Keep in sync with elementwiseWGSL.
const elementwiseWorkgroupSize = 256

// elementwiseMaxWorkgroups caps how many workgroups the elementwise kernels
// launch; larger inputs are covered by their grid-stride loops.
const elementwiseMaxWorkgroups = 1024

// elementwiseWGSL returns an elementwise kernel over params.n elements.
// bindings declares the storage buffers (bindings 0, 1, ...; the Params
// uniform follows them), each as "<access>> <name>: <type>", extraParams declares Params fields after n, and
// body is the loop body, which computes element i.
func elementwiseWGSL(bindings []string, extraParams, body string) string {
	src := "struct Params {\n    n: u32,\n" + extraParams + "}\n\n"
	for i, b := range bindings {
		src += fmt.Sprintf("@group(0) @binding(%d) var<storage, %s;\n", i, b)
	}
	src += fmt.Sprintf("@group(0) @binding(%d) var<uniform> params: Params;\n", len(bindings))
	return src + `
@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let stride = nwg.x * 256u;
    for (var i = gid.x; i < params.n; i = i + stride) {
` + body + `
    }
}
`
}

var (
	addWGSL = elementwiseWGSL(
		[]string{"read> a: array<f32>", "read> b: array<f32>", "read_write> y: array<f32>"},
		"    _pad0: u32,\n    _pad1: u32,\n    _pad2: u32,\n",
		"        y[i] = a[i] + b[i];")

	addIntoWGSL = elementwiseWGSL(
		[]string{"read> src: array<f32>", "read_write> dst: array<f32>"},
		"    _pad0: u32,\n    _pad1: u32,\n    _pad2: u32,\n",
		"        dst[i] = dst[i] + src[i];")

	copyWGSL = elementwiseWGSL(
		[]string{"read> src: array<f32>", "read_write> dst: array<f32>"},
		"    _pad0: u32,\n    _pad1: u32,\n    _pad2: u32,\n",
		"        dst[i] = src[i];")

	reluWGSL = elementwiseWGSL(
		[]string{"read> x: array<f32>", "read_write> y: array<f32>"},
		"    _pad0: u32,\n    _pad1: u32,\n    _pad2: u32,\n",
		"        y[i] = max(x[i], 0.0);")

	reluBackpropWGSL = elementwiseWGSL(
		[]string{"read> x: array<f32>", "read> djdy: array<f32>", "read_write> djdx: array<f32>"},
		"    _pad0: u32,\n    _pad1: u32,\n    _pad2: u32,\n",
		"        if (x[i] > 0.0) {\n            djdx[i] = djdx[i] + djdy[i];\n        }")

	// adamWGSL is one Adam step; see toolbox.Accelerator.AdamUpdate.
	adamWGSL = elementwiseWGSL(
		[]string{"read> g: array<f32>", "read_write> p: array<f32>", "read_write> m: array<f32>", "read_write> v: array<f32>"},
		"    alphaT: f32,\n    beta1: f32,\n    beta2: f32,\n    epsilon: f32,\n    _pad0: u32,\n    _pad1: u32,\n    _pad2: u32,\n",
		`        let gi = g[i];
        let mi = params.beta1 * m[i] + (1.0 - params.beta1) * gi;
        let vi = params.beta2 * v[i] + (1.0 - params.beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        p[i] = p[i] - params.alphaT * mi / (sqrt(vi) + params.epsilon);`)
)

// crossEntropyGradWGSL computes the gradient of the mean sparse categorical
// cross-entropy loss with respect to the logits a; see
// toolbox.SparseCategoricalCrossEntropyLossGradient.  Shapes: y (B), a and
// djda (B, C).  Each invocation handles one row, grid-striding over rows.
// The class count is small (10 for MNIST), so a row per invocation is
// plenty.
const crossEntropyGradWGSL = `
struct Params {
    B: u32,
    C: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> djda: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let B = params.B;
    let C = params.C;
    let stride = nwg.x * 256u;
    for (var k = gid.x; k < B; k = k + stride) {
        let row = k * C;
        // For stability, use softmax(v) = softmax(v - max(v)).
        var maxa = a[row];
        for (var i = 1u; i < C; i = i + 1u) {
            maxa = max(maxa, a[row + i]);
        }
        var sum = 0.0;
        for (var i = 0u; i < C; i = i + 1u) {
            sum = sum + exp(a[row + i] - maxa);
        }
        for (var i = 0u; i < C; i = i + 1u) {
            // Clamp to match the host-side loss functions.
            var g = clamp(exp(a[row + i] - maxa) / sum, 1e-7, 1.0 - 1e-7);
            if (y[k] == f32(i)) {
                g = g - 1.0;
            }
            djda[row + i] = g / f32(B);
        }
    }
}
`
