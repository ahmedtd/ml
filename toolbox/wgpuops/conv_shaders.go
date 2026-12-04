package wgpuops

// The convolution kernels use "implicit GEMM": each is one of the tiled
// matrix products above (denseWGSL, djdwWGSL, djdxWGSL) where one operand is
// a virtual matrix whose elements are computed from the raw tensor as the
// tiles are loaded.  Nothing larger than the raw tensors is ever uploaded or
// allocated on the GPU.
//
// With M = N*OH*OW output pixels and K = KH*KW*Cin taps per patch, the
// virtual matrix for the forward and djdw kernels is the classic im2col
// matrix, here (M, K) with one patch per row:
//
//	patch(m, k) = x[n, oh*sH - pH + kh, ow*sW - pW + kw, ci]
//	    where m = (n, oh, ow) and k = (kh, kw, ci) in row-major order,
//	    and out-of-bounds pixels are 0.
//
// Then forward is y(M, Cout) = patch * transpose(w) + b, the same shape of
// product as dense, and djdw(Cout, K) = transpose(djdy) * patch, the same as
// the dense djdw.  Since ci is the innermost component of k, adjacent
// invocations walking k still read (mostly) adjacent addresses.
//
// djdx is computed as a gather rather than the usual col2im scatter, since
// WGSL has no float atomics to resolve the scatter's write conflicts.  With P
// = N*H*W input pixels and R = KH*KW*Cout:
//
//	djdx(P, Cin) = gathered(P, R) * wr(R, Cin)
//	gathered(p, r) = djdy[n, oh, ow, co]
//	    where p = (n, ih, iw), r = (kh, kw, co), and oh = (ih + pH - kh) / sH
//	    (ow likewise), or 0 if that division isn't exact or lands outside
//	    the output.
//	wr(r, ci) = w[co, kh, kw, ci]
//
// With stride s > 1, all but 1/s^2 of the gathered elements are zeros.

// convParamsWGSL declares the Params struct shared by the convolution
// kernels.  Keep in sync with convParams.
const convParamsWGSL = `
struct Params {
    N: u32, H: u32, W: u32, Cin: u32,
    OH: u32, OW: u32, KH: u32, KW: u32,
    Cout: u32, sH: u32, sW: u32, pH: u32,
    pW: u32, M: u32, K: u32, P: u32,
    R: u32, splitRows: u32, _pad1: u32, _pad2: u32,
}
`

// convPatchWGSL defines patch(m, k), reading the module's x binding.
const convPatchWGSL = `
fn patch(m: u32, k: u32) -> f32 {
    if (m >= params.M || k >= params.K) {
        return 0.0;
    }
    let ow = m % params.OW;
    let t = m / params.OW;
    let oh = t % params.OH;
    let n = t / params.OH;

    let ci = k % params.Cin;
    let t2 = k / params.Cin;
    let kw = t2 % params.KW;
    let kh = t2 / params.KW;

    let ih = i32(oh * params.sH + kh) - i32(params.pH);
    let iw = i32(ow * params.sW + kw) - i32(params.pW);
    if (ih < 0 || iw < 0 || ih >= i32(params.H) || iw >= i32(params.W)) {
        return 0.0;
    }
    return x[((n * params.H + u32(ih)) * params.W + u32(iw)) * params.Cin + ci];
}
`

// conv2dWGSL computes y(M, Cout) = patch(M, K) * transpose(w(Cout, K)) + b.
// Workgroup (wx, wy) computes y[16*wy .. 16*wy+16, 16*wx .. 16*wx+16].  See
// denseWGSL.
const conv2dWGSL = convParamsWGSL + convPatchWGSL + `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// xTile[mm][kk] = patch(16*ty + mm, k0 + kk)
var<workgroup> xTile: array<array<f32, 17>, 16>;
// wTile[oo][kk] = w[16*wid.x + oo, k0 + kk]
var<workgroup> wTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Row tile index; see "Large grids" above denseWGSL.
    let ty = wid.y + wid.z * nwg.y;
    let M = params.M;
    let K = params.K;
    let O = params.Cout;

    var acc = 0.0;
    for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
        // patch and w both have k (mostly) contiguous, so lid.x walks k.
        let k = k0 + lid.x;

        xTile[lid.y][lid.x] = patch(ty * 16u + lid.y, k);

        let wo = wid.x * 16u + lid.y;
        var wv = 0.0;
        if (wo < O && k < K) {
            wv = w[wo * K + k];
        }
        wTile[lid.y][lid.x] = wv;

        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            acc = acc + xTile[lid.y][kk] * wTile[lid.x][kk];
        }
        workgroupBarrier();
    }

    let m = ty * 16u + lid.y;
    let o = wid.x * 16u + lid.x;
    if (m < M && o < O) {
        y[m * O + o] = acc + bias[o];
    }
}
`

// conv2dDjdwWGSL computes djdw(Cout, K) = transpose(djdy(M, Cout)) *
// patch(M, K), in split partial sums.  See djdwWGSL for the tiling.
//
// The sum over the M = N*OH*OW output pixels is long, while djdw is small
// (for a first layer, 16 output channels x 9 taps fit in one tile), so a
// single workgroup per output tile would leave the GPU nearly idle.  Instead
// the rows are divided into splits of params.splitRows (a multiple of 16) and
// each workgroup sums one split of one tile:
//
//	partial[s, o, k] = sum over m in split s of djdy[m, o] * patch(m, k)
//
// The splits are laid out along the x dimension of the grid: wid.x = s *
// tilesX + (k tile).  colSumAccumulateWGSL then adds partial, summed over s,
// into djdw; see split.go.
const conv2dDjdwWGSL = convParamsWGSL + convPatchWGSL + `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> djdy: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// gTile[oo][mm] = djdy[m0 + mm, 16*ty + oo]
var<workgroup> gTile: array<array<f32, 17>, 16>;
// xTile[kk][mm] = patch(m0 + mm, 16*tx + kk)
var<workgroup> xTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Row tile index; see "Large grids" above denseWGSL.
    let ty = wid.y + wid.z * nwg.y;
    let M = params.M;
    let K = params.K;
    let O = params.Cout;

    let tilesX = (K + 15u) / 16u;
    let tx = wid.x % tilesX;
    let s = wid.x / tilesX;
    let mBegin = s * params.splitRows;
    let mEnd = min(M, mBegin + params.splitRows);

    var acc = 0.0;
    for (var m0 = mBegin; m0 < mEnd; m0 = m0 + 16u) {
        // The sum is over m, the outer index of both djdy and patch.  lid.x
        // walks their contiguous indices (o and k), and lid.y walks m; the
        // elements are stored transposed in the tiles.
        let m = m0 + lid.y;

        let go = ty * 16u + lid.x;
        var gv = 0.0;
        var xv = 0.0;
        if (m < mEnd) {
            if (go < O) {
                gv = djdy[m * O + go];
            }
            xv = patch(m, tx * 16u + lid.x);
        }
        gTile[lid.x][lid.y] = gv;
        xTile[lid.x][lid.y] = xv;

        workgroupBarrier();
        for (var mm = 0u; mm < 16u; mm = mm + 1u) {
            acc = acc + gTile[lid.y][mm] * xTile[lid.x][mm];
        }
        workgroupBarrier();
    }

    let o = ty * 16u + lid.y;
    let k = tx * 16u + lid.x;
    if (o < O && k < K) {
        partial[(s * O + o) * K + k] = acc;
    }
}
`

// conv2dDjdxWGSL computes djdx(P, Cin) += gathered(P, R) * wr(R, Cin).
// Workgroup (wx, wy) computes djdx[16*wy .. 16*wy+16, 16*wx .. 16*wx+16].  See
// djdxWGSL.
//
// TODO: With stride s > 1, only 1/s^2 of the (input pixel, kernel tap) pairs
// line up with an output pixel; the rest of gathered() is zeros, so most of
// the loop over R is wasted (3/4 of it at stride 2).  Splitting the input
// pixels by stride phase (ih % sH, iw % sW), and dispatching each phase with
// only the taps that can reach it, would eliminate the zeros.
const conv2dDjdxWGSL = convParamsWGSL + `
@group(0) @binding(0) var<storage, read> djdy: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> djdx: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn gathered(p: u32, r: u32) -> f32 {
    if (p >= params.P || r >= params.R) {
        return 0.0;
    }
    let iw = p % params.W;
    let t = p / params.W;
    let ih = t % params.H;
    let n = t / params.H;

    let co = r % params.Cout;
    let t2 = r / params.Cout;
    let kw = t2 % params.KW;
    let kh = t2 / params.KW;

    let th = i32(ih + params.pH) - i32(kh);
    let tw = i32(iw + params.pW) - i32(kw);
    if (th < 0 || tw < 0) {
        return 0.0;
    }
    let uh = u32(th);
    let uw = u32(tw);
    if (uh % params.sH != 0u || uw % params.sW != 0u) {
        return 0.0;
    }
    let oh = uh / params.sH;
    let ow = uw / params.sW;
    if (oh >= params.OH || ow >= params.OW) {
        return 0.0;
    }
    return djdy[((n * params.OH + oh) * params.OW + ow) * params.Cout + co];
}

fn wr(r: u32, ci: u32) -> f32 {
    if (r >= params.R || ci >= params.Cin) {
        return 0.0;
    }
    let co = r % params.Cout;
    let t2 = r / params.Cout;
    let kw = t2 % params.KW;
    let kh = t2 / params.KW;
    return w[((co * params.KH + kh) * params.KW + kw) * params.Cin + ci];
}

// gTile[pp][rr] = gathered(16*ty + pp, r0 + rr)
var<workgroup> gTile: array<array<f32, 17>, 16>;
// wTile[cc][rr] = wr(r0 + rr, 16*wid.x + cc)
var<workgroup> wTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Row tile index; see "Large grids" above denseWGSL.
    let ty = wid.y + wid.z * nwg.y;
    let P = params.P;
    let R = params.R;
    let C = params.Cin;

    var acc = 0.0;
    for (var r0 = 0u; r0 < R; r0 = r0 + 16u) {
        // co is the innermost component of r and contiguous in djdy, so
        // lid.x walks r.
        gTile[lid.y][lid.x] = gathered(ty * 16u + lid.y, r0 + lid.x);

        // ci is contiguous in w, so lid.x walks ci and lid.y walks r; the
        // elements are stored transposed in the tile.
        wTile[lid.x][lid.y] = wr(r0 + lid.y, wid.x * 16u + lid.x);

        workgroupBarrier();
        for (var rr = 0u; rr < 16u; rr = rr + 1u) {
            acc = acc + gTile[lid.y][rr] * wTile[lid.x][rr];
        }
        workgroupBarrier();
    }

    let p = ty * 16u + lid.y;
    let ci = wid.x * 16u + lid.x;
    if (p < P && ci < C) {
        djdx[p * C + ci] = djdx[p * C + ci] + acc;
    }
}
`
