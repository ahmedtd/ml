package wgpuops

// reluWorkgroupSize is the number of invocations per workgroup for the ReLU
// kernel.  Keep in sync with reluWGSL.
const reluWorkgroupSize = 256

// reluMaxWorkgroups caps how many workgroups the ReLU kernel launches; larger
// inputs are covered by its grid-stride loop.
const reluMaxWorkgroups = 1024

// denseTile is the edge length of the square tiles used by the dense kernel.
// Each workgroup is denseTile x denseTile invocations and computes one
// denseTile x denseTile block of the output.  Keep in sync with denseWGSL.
const denseTile = 16

// denseWGSL computes a[k, i] = sum_j w[i, j] * x[k, j] + b[i], i.e.
// a = x * transpose(w) + b, with all matrices row-major.
//
// Workgroup (wx, wy) computes output columns [16*wx, 16*wx+16) for batch rows
// [16*wy, 16*wy+16).  The input dimension is walked in tiles of 16: each
// invocation loads one element of the W tile and one element of the X tile
// into workgroup memory, then all invocations accumulate from the shared
// tiles.
const denseWGSL = `
struct Params {
    batchSize: u32,
    inputSize: u32,
    outputSize: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> a: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// wTile[r][c] = w[16*wid.x + r, j0 + c]
var<workgroup> wTile: array<array<f32, 16>, 16>;
// xTile[r][c] = x[16*wid.y + r, j0 + c]
var<workgroup> xTile: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let inputSize = params.inputSize;
    let outputSize = params.outputSize;
    let batchSize = params.batchSize;

    // Output element computed by this invocation.
    let i = wid.x * 16u + lid.x;
    let k = wid.y * 16u + lid.y;

    // Rows of W and X loaded by this invocation.
    let wRow = wid.x * 16u + lid.y;
    let xRow = wid.y * 16u + lid.y;

    var acc = 0.0;
    let numTiles = (inputSize + 15u) / 16u;
    for (var t = 0u; t < numTiles; t = t + 1u) {
        let col = t * 16u + lid.x;

        var wv = 0.0;
        if (wRow < outputSize && col < inputSize) {
            wv = w[wRow * inputSize + col];
        }
        wTile[lid.y][lid.x] = wv;

        var xv = 0.0;
        if (xRow < batchSize && col < inputSize) {
            xv = x[xRow * inputSize + col];
        }
        xTile[lid.y][lid.x] = xv;

        workgroupBarrier();

        for (var jj = 0u; jj < 16u; jj = jj + 1u) {
            acc = acc + wTile[lid.x][jj] * xTile[lid.y][jj];
        }

        workgroupBarrier();
    }

    if (i < outputSize && k < batchSize) {
        a[k * outputSize + i] = acc + b[i];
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
