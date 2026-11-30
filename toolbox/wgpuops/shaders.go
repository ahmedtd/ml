package wgpuops

// reluWorkgroupSize is the number of invocations per workgroup for the ReLU
// kernel.  Keep in sync with reluWGSL.
const reluWorkgroupSize = 256

// reluMaxWorkgroups caps how many workgroups the ReLU kernel launches; larger
// inputs are covered by its grid-stride loop.
const reluMaxWorkgroups = 1024

// matmulTile is the edge length of the square tiles used by the matmul
// kernel.  Each workgroup is matmulTile x matmulTile invocations and computes
// one matmulTile x matmulTile block of the output.  Keep in sync with
// matmulWGSL.
const matmulTile = 16

// Flags for the matmul kernel's params.flags field.
const (
	matmulFlagGate = 1 << 0
	matmulFlagBias = 1 << 1
)

// matmulWGSL computes
//
//	out[r, c] = sum_t (L[r, t] * G[r, t]) * R[c, t] + bias[c]
//
// i.e. out = (L ⊙ G) * transpose(R) + bias, with all matrices row-major.
// Shapes: L and G are (M, K), R is (N, K), bias is (N), out is (M, N).
//
// G is only read if flags has matmulFlagGate, and bias is only read if flags
// has matmulFlagBias; otherwise they may be bound to placeholder buffers.
//
// Workgroup (wx, wy) computes output columns [16*wx, 16*wx+16) for rows
// [16*wy, 16*wy+16).  The inner dimension is walked in tiles of 16: each
// invocation loads one element of the L tile and one element of the R tile
// into workgroup memory, then all invocations accumulate from the shared
// tiles.
const matmulWGSL = `
struct Params {
    M: u32,
    N: u32,
    K: u32,
    flags: u32,
}

const FLAG_GATE: u32 = 1u;
const FLAG_BIAS: u32 = 2u;

@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> R: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

// lTile[r][t] = (L ⊙ G)[16*wid.y + r, t0 + t]
var<workgroup> lTile: array<array<f32, 16>, 16>;
// rTile[c][t] = R[16*wid.x + c, t0 + t]
var<workgroup> rTile: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let M = params.M;
    let N = params.N;
    let K = params.K;
    let gate = (params.flags & FLAG_GATE) != 0u;

    // Output element computed by this invocation.
    let r = wid.y * 16u + lid.y;
    let c = wid.x * 16u + lid.x;

    // Rows of L and R loaded by this invocation.
    let lRow = wid.y * 16u + lid.y;
    let rRow = wid.x * 16u + lid.y;

    var acc = 0.0;
    let numTiles = (K + 15u) / 16u;
    for (var tile = 0u; tile < numTiles; tile = tile + 1u) {
        let t = tile * 16u + lid.x;

        var lv = 0.0;
        if (lRow < M && t < K) {
            let idx = lRow * K + t;
            lv = L[idx];
            if (gate) {
                lv = lv * G[idx];
            }
        }
        lTile[lid.y][lid.x] = lv;

        var rv = 0.0;
        if (rRow < N && t < K) {
            rv = R[rRow * K + t];
        }
        rTile[lid.y][lid.x] = rv;

        workgroupBarrier();

        for (var tt = 0u; tt < 16u; tt = tt + 1u) {
            acc = acc + lTile[lid.y][tt] * rTile[lid.x][tt];
        }

        workgroupBarrier();
    }

    if (r < M && c < N) {
        if ((params.flags & FLAG_BIAS) != 0u) {
            acc = acc + bias[c];
        }
        out[r * N + c] = acc;
    }
}
`

// rowDot2WorkgroupSize is the number of invocations per workgroup for the
// rowDot2 kernel.  Keep in sync with rowDot2WGSL.
const rowDot2WorkgroupSize = 256

// rowDot2WGSL computes out[r] = sum_t X[r, t] * Y[r, t] for (M, K) row-major
// X and Y.  If params.hasY is 0, Y is not read and is treated as all ones.  Each workgroup reduces one row at a time, grid-striding over rows
// so that M may exceed the per-dimension dispatch limit.
const rowDot2WGSL = `
struct Params {
    M: u32,
    K: u32,
    hasY: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let M = params.M;
    let K = params.K;
    let hasY = params.hasY != 0u;

    // The loop bound depends only on workgroup-uniform values, so every
    // invocation in the workgroup reaches the barriers together.
    for (var r = wid.x; r < M; r = r + nwg.x) {
        let base = r * K;
        var acc = 0.0;
        for (var t = lid.x; t < K; t = t + 256u) {
            if (hasY) {
                acc = acc + X[base + t] * Y[base + t];
            } else {
                acc = acc + X[base + t];
            }
        }
        scratch[lid.x] = acc;
        workgroupBarrier();

        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (lid.x < s) {
                scratch[lid.x] = scratch[lid.x] + scratch[lid.x + s];
            }
            workgroupBarrier();
        }

        if (lid.x == 0u) {
            out[r] = scratch[0];
        }
        // Don't let the next row's writes to scratch race with the read
        // above.
        workgroupBarrier();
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
