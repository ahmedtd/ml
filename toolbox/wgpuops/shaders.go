package wgpuops

// reluWorkgroupSize is the number of invocations per workgroup for the ReLU
// kernel.  Keep in sync with reluWGSL.
const reluWorkgroupSize = 256

// reluMaxWorkgroups caps how many workgroups the ReLU kernel launches; larger
// inputs are covered by its grid-stride loop.
const reluMaxWorkgroups = 1024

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
// workgroups per dispatch dimension, so runKernel may fold the rows over the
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

// djdwWGSL computes the gradient of the loss with respect to a dense layer's
// weights:
//
//	djdw[o, i] = sum_b djda[b, o] * dadz[b, o] * x[b, i]
//
// Shapes: x (B, I), djda and dadz (B, O), djdw (O, I).  If params.hasDadz is
// 0, dadz is not read and is treated as all ones.  Workgroup (wx, wy) computes
// djdw[16*wy .. 16*wy+16, 16*wx .. 16*wx+16].
const djdwWGSL = `
struct Params {
    B: u32,
    I: u32,
    O: u32,
    hasDadz: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> djda: array<f32>;
@group(0) @binding(2) var<storage, read> dadz: array<f32>;
@group(0) @binding(3) var<storage, read_write> djdw: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// gTile[oo][bb] = (djda ⊙ dadz)[b0 + bb, 16*ty + oo]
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
    let hasDadz = params.hasDadz != 0u;

    var acc = 0.0;
    for (var b0 = 0u; b0 < B; b0 = b0 + 16u) {
        // The sum is over b, but x and djda both have b as their outer
        // index.  lid.x walks their contiguous indices (i and o), and lid.y
        // walks b; the elements are stored transposed in the tiles.
        let b = b0 + lid.y;

        let go = ty * 16u + lid.x;
        var gv = 0.0;
        if (b < B && go < O) {
            let idx = b * O + go;
            gv = djda[idx];
            if (hasDadz) {
                gv = gv * dadz[idx];
            }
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
        djdw[o * I + i] = acc;
    }
}
`

// djdxWGSL computes the gradient of the loss with respect to a dense layer's
// input:
//
//	djdx[b, i] = sum_o djda[b, o] * dadz[b, o] * w[o, i]
//
// Shapes: djda and dadz (B, O), w (O, I), djdx (B, I).  If params.hasDadz is
// 0, dadz is not read and is treated as all ones.  Workgroup (wx, wy) computes
// djdx[16*wy .. 16*wy+16, 16*wx .. 16*wx+16].
const djdxWGSL = `
struct Params {
    B: u32,
    I: u32,
    O: u32,
    hasDadz: u32,
}

@group(0) @binding(0) var<storage, read> djda: array<f32>;
@group(0) @binding(1) var<storage, read> dadz: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> djdx: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// gTile[bb][oo] = (djda ⊙ dadz)[16*ty + bb, o0 + oo]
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
    let hasDadz = params.hasDadz != 0u;

    var acc = 0.0;
    for (var o0 = 0u; o0 < O; o0 = o0 + 16u) {
        // djda has o contiguous, so lid.x walks o.
        let gb = ty * 16u + lid.y;
        let go = o0 + lid.x;
        var gv = 0.0;
        if (gb < B && go < O) {
            let idx = gb * O + go;
            gv = djda[idx];
            if (hasDadz) {
                gv = gv * dadz[idx];
            }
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
        djdx[b * I + i] = acc;
    }
}
`

// colDot2WorkgroupSize is the number of invocations per workgroup for the
// colDot2 kernel.  Keep in sync with colDot2WGSL.
const colDot2WorkgroupSize = 256

// colDot2MaxWorkgroups caps how many workgroups the colDot2 kernel launches;
// larger problems are covered by the grid-stride loop.
const colDot2MaxWorkgroups = 1024

// colDot2WGSL computes out[c] = sum_r X[r, c] * Y[r, c] for (M, N) row-major X
// and Y.  If params.hasY is 0, Y is not read and is treated as all ones.
//
// Each invocation sums one column, walking down the rows.  At every step,
// adjacent invocations read adjacent addresses, so the reads are coalesced.
// Invocations grid-stride over columns so that N may exceed the dispatch
// limit.
const colDot2WGSL = `
struct Params {
    M: u32,
    N: u32,
    hasY: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let M = params.M;
    let N = params.N;
    let hasY = params.hasY != 0u;
    let stride = nwg.x * 256u;
    for (var c = gid.x; c < N; c = c + stride) {
        var acc = 0.0;
        for (var r = 0u; r < M; r = r + 1u) {
            let idx = r * N + c;
            if (hasY) {
                acc = acc + X[idx] * Y[idx];
            } else {
                acc = acc + X[idx];
            }
        }
        out[c] = acc;
    }
}
`

// colSumPartialWGSL computes partial column sums of (M, N) row-major X,
// optionally weighted by Y (as in colDot2WGSL):
//
//	partial[s, c] = sum over rows r in split s of X[r, c] * Y[r, c]
//
// where split s is rows [s*splitRows, (s+1)*splitRows).  colDot2WGSL alone
// runs one invocation per column, which leaves the GPU idle when there are
// few columns and many rows (a bias gradient over every pixel of a batch of
// images); this kernel also spreads the rows over workgroups, and colDot2WGSL
// then reduces the (splits, N) partial sums.
//
// Workgroup (wx, s) covers columns 16*wx .. 16*wx+16 of split s.  Within it,
// lid.x walks columns (so adjacent invocations read adjacent addresses) and
// the 16 lid.y lanes stride through the split's rows; the lanes' sums are
// then added up in workgroup memory.
const colSumPartialWGSL = `
struct Params {
    M: u32,
    N: u32,
    hasY: u32,
    splitRows: u32,
}

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> sums: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let M = params.M;
    let N = params.N;
    let hasY = params.hasY != 0u;
    let c = wid.x * 16u + lid.x;
    let s = wid.y;
    let rEnd = min(M, (s + 1u) * params.splitRows);

    var acc = 0.0;
    if (c < N) {
        for (var r = s * params.splitRows + lid.y; r < rEnd; r = r + 16u) {
            let idx = r * N + c;
            if (hasY) {
                acc = acc + X[idx] * Y[idx];
            } else {
                acc = acc + X[idx];
            }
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

// reluGradWGSL computes dadz[i] = 1 if z[i] > 0, else 0, using a grid-stride
// loop.  It shares reluWorkgroupSize and reluMaxWorkgroups with reluWGSL.
const reluGradWGSL = `
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read_write> dadz: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let stride = nwg.x * 256u;
    for (var i = gid.x; i < params.n; i = i + stride) {
        dadz[i] = select(0.0, 1.0, z[i] > 0.0);
    }
}
`

// reluWGSL applies z[i] = max(z[i], 0) in place using a grid-stride loop.
const reluWGSL = `
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read_write> z: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let stride = nwg.x * 256u;
    for (var i = gid.x; i < params.n; i = i + stride) {
        z[i] = max(z[i], 0.0);
    }
}
`
