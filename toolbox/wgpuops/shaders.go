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
	// L (and G) are stored as (K, M) rather than (M, K).
	matmulFlagLKMajor = 1 << 2
	// R is stored as (K, N) rather than (N, K).
	matmulFlagRKMajor = 1 << 3
)

// matmulWGSL computes
//
//	out[r, c] = sum_t (L[r, t] * G[r, t]) * R[c, t] + bias[c]
//
// i.e. out = (L ⊙ G) * transpose(R) + bias.  Logically L and G are (M, K), R
// is (N, K), bias is (N), and out is (M, N), all row-major.  The flags allow L
// and G to instead be stored as (K, M) (matmulFlagLKMajor) and R as (K, N)
// (matmulFlagRKMajor), so callers never need to transpose their inputs.
//
// G is only read if flags has matmulFlagGate, and bias is only read if flags
// has matmulFlagBias; otherwise they may be bound to placeholder buffers.
//
// Workgroup (wx, wy) computes output columns [16*wx, 16*wx+16) for rows
// [16*wy, 16*wy+16).  The inner dimension is walked in tiles of 16: each
// invocation loads one element of the L tile and one element of the R tile
// into workgroup memory, then all invocations accumulate from the shared
// tiles.  Whatever the storage layout, adjacent invocations (adjacent lid.x)
// load adjacent addresses, so global memory reads stay coalesced; only the
// position the element is stored at in the tile changes.  The tiles' rows are
// padded to 17 elements so that the column-wise tile stores of the K-major
// layouts don't all hit the same memory bank.
const matmulWGSL = `
struct Params {
    M: u32,
    N: u32,
    K: u32,
    flags: u32,
}

const FLAG_GATE: u32 = 1u;
const FLAG_BIAS: u32 = 2u;
const FLAG_L_K_MAJOR: u32 = 4u;
const FLAG_R_K_MAJOR: u32 = 8u;

@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> R: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

// lTile[r][t] = (L ⊙ G)[16*wid.y + r, t0 + t]
var<workgroup> lTile: array<array<f32, 17>, 16>;
// rTile[c][t] = R[16*wid.x + c, t0 + t]
var<workgroup> rTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let M = params.M;
    let N = params.N;
    let K = params.K;
    let gate = (params.flags & FLAG_GATE) != 0u;
    let lKMajor = (params.flags & FLAG_L_K_MAJOR) != 0u;
    let rKMajor = (params.flags & FLAG_R_K_MAJOR) != 0u;

    // Output element computed by this invocation.
    let r = wid.y * 16u + lid.y;
    let c = wid.x * 16u + lid.x;

    var acc = 0.0;
    let numTiles = (K + 15u) / 16u;
    for (var tile = 0u; tile < numTiles; tile = tile + 1u) {
        let t0 = tile * 16u;

        // Load one element of the L tile.  In the (M, K) layout, lid.x walks
        // the contiguous K index; in the (K, M) layout, it walks M.
        var lr: u32;  // Tile row (offset in M)
        var lt: u32;  // Tile column (offset in K)
        if (lKMajor) {
            lr = lid.x;
            lt = lid.y;
        } else {
            lr = lid.y;
            lt = lid.x;
        }
        let lRow = wid.y * 16u + lr;
        let lCol = t0 + lt;
        var lv = 0.0;
        if (lRow < M && lCol < K) {
            var idx: u32;
            if (lKMajor) {
                idx = lCol * M + lRow;
            } else {
                idx = lRow * K + lCol;
            }
            lv = L[idx];
            if (gate) {
                lv = lv * G[idx];
            }
        }
        lTile[lr][lt] = lv;

        // Likewise for the R tile.
        var rr: u32;  // Tile row (offset in N)
        var rt: u32;  // Tile column (offset in K)
        if (rKMajor) {
            rr = lid.x;
            rt = lid.y;
        } else {
            rr = lid.y;
            rt = lid.x;
        }
        let rRow = wid.x * 16u + rr;
        let rCol = t0 + rt;
        var rv = 0.0;
        if (rRow < N && rCol < K) {
            if (rKMajor) {
                rv = R[rCol * N + rRow];
            } else {
                rv = R[rRow * K + rCol];
            }
        }
        rTile[rr][rt] = rv;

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
