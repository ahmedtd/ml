package wgpuops

// Operations for transformer models: broadcast multiplies, activations,
// batched matrix products, axis permutations, softmax, and normalization.
// See toolbox.Accelerator for their definitions.

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Broadcast elementwise kernels: b (size params.nb) is repeated along the
// leading dimensions of a (size params.n).
var (
	addBroadcastWGSL = elementwiseWGSL(
		[]string{"read> a: array<f32>", "read> b: array<f32>", "read_write> y: array<f32>"},
		"    nb: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
		"        y[i] = a[i] + b[i % params.nb];")

	mulWGSL = elementwiseWGSL(
		[]string{"read> a: array<f32>", "read> b: array<f32>", "read_write> y: array<f32>"},
		"    nb: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
		"        y[i] = a[i] * b[i % params.nb];")

	mulAddIntoWGSL = elementwiseWGSL(
		[]string{"read> a: array<f32>", "read> b: array<f32>", "read_write> dst: array<f32>"},
		"    nb: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
		"        dst[i] = dst[i] + a[i] * b[i % params.nb];")
)

// colSumProductPartialWGSL is colSumPartialWGSL for the column sums of an
// elementwise product X * Y: partial[s, c] = sum over split s's rows r of
// X[r, c] * Y[r, c].  See split.go.
const colSumProductPartialWGSL = `
struct Params {
    M: u32,
    N: u32,
    splitRows: u32,
    _pad0: u32,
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
    let c = wid.x * 16u + lid.x;
    let s = wid.y;
    let rEnd = min(M, (s + 1u) * params.splitRows);

    var acc = 0.0;
    if (c < N) {
        for (var r = s * params.splitRows + lid.y; r < rEnd; r = r + 16u) {
            acc = acc + X[r * N + c] * Y[r * N + c];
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

// activationFnsWGSL defines the activations and their derivatives, selected
// by an act.Activation value.  Keep in sync with package act.
//
// tanh and exp are computed via exp of a non-positive argument, so they
// can't overflow for large |x| (WGSL implementations may not handle
// infinities).
const activationFnsWGSL = `
fn sigmoid(x: f32) -> f32 {
    let e = exp(-abs(x));
    if (x >= 0.0) {
        return 1.0 / (1.0 + e);
    }
    return e / (1.0 + e);
}

fn stableTanh(x: f32) -> f32 {
    let e = exp(-2.0 * abs(x));
    return sign(x) * (1.0 - e) / (1.0 + e);
}

const geluC = 0.7978845608028654;

// normalTail(x) is the probability that a standard normal variable is more than
// |x|, to a relative error of about 1e-6.  It's half of erfc(|x|/sqrt(2)), by
// the rational Chebyshev approximation in Numerical Recipes (erfcc).
fn normalTail(x: f32) -> f32 {
    let z = min(abs(x), 13.0) * 0.70710678;
    let t = 1.0 / (1.0 + 0.5 * z);
    let p = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    return 0.5 * t * exp(-z * z + p);
}

fn actF(kind: u32, x: f32) -> f32 {
    switch kind {
        case 1u: { // GELUTanh
            return 0.5 * x * (1.0 + stableTanh(geluC * (x + 0.044715 * x * x * x)));
        }
        case 2u: { // QuickGELU
            return x * sigmoid(1.702 * x);
        }
        case 3u: { // SiLU
            return x * sigmoid(x);
        }
        case 5u: { // Sigmoid
            return sigmoid(x);
        }
        case 6u: { // Softplus
            return max(x, 0.0) + log(1.0 + exp(-abs(x)));
        }
        case 7u: { // SiTUGate
            return 4.0 * stableTanh(0.25 * x) * sigmoid(x);
        }
        case 8u: { // SiTUValue
            return 25.0 * stableTanh(x / 25.0);
        }
        case 9u: { // SignedSqrt
            return sign(x) * sqrt(max(abs(x), 1e-6));
        }
        case 10u: { // Sin
            return sin(x);
        }
        case 11u: { // GELU
            return max(x, 0.0) - abs(x) * normalTail(x);
        }
        default: { // Tanh
            return stableTanh(x);
        }
    }
}

fn actDF(kind: u32, x: f32) -> f32 {
    switch kind {
        case 1u: { // GELUTanh
            let t = stableTanh(geluC * (x + 0.044715 * x * x * x));
            return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * geluC * (1.0 + 3.0 * 0.044715 * x * x);
        }
        case 2u: { // QuickGELU
            let s = sigmoid(1.702 * x);
            return s + 1.702 * x * s * (1.0 - s);
        }
        case 3u: { // SiLU
            let s = sigmoid(x);
            return s * (1.0 + x * (1.0 - s));
        }
        case 5u: { // Sigmoid
            let s = sigmoid(x);
            return s * (1.0 - s);
        }
        case 6u: { // Softplus
            return sigmoid(x);
        }
        case 7u: { // SiTUGate
            let t = stableTanh(0.25 * x);
            let s = sigmoid(x);
            return (1.0 - t * t) * s + 4.0 * t * s * (1.0 - s);
        }
        case 8u: { // SiTUValue
            let t = stableTanh(x / 25.0);
            return 1.0 - t * t;
        }
        case 9u: { // SignedSqrt
            return select(0.5 / sqrt(abs(x)), 0.0, abs(x) <= 1e-6);
        }
        case 10u: { // Sin
            return cos(x);
        }
        case 11u: { // GELU
            let q = normalTail(x);
            return select(q, 1.0 - q, x > 0.0) + x * exp(-0.5 * x * x) * 0.39894228;
        }
        default: { // Tanh
            let t = stableTanh(x);
            return 1.0 - t * t;
        }
    }
}
`

var (
	activationWGSL = activationFnsWGSL + elementwiseWGSL(
		[]string{"read> x: array<f32>", "read_write> y: array<f32>"},
		"    kind: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
		"        y[i] = actF(params.kind, x[i]);")

	activationBackpropWGSL = activationFnsWGSL + elementwiseWGSL(
		[]string{"read> x: array<f32>", "read> djdy: array<f32>", "read_write> djdx: array<f32>"},
		"    kind: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
		"        djdx[i] = djdx[i] + djdy[i] * actDF(params.kind, x[i]);")
)

// matmulSmallWGSL is matmulWGSL with 16x16 tiles of y, for products with
// too few of matmulWGSL's tiles to keep the GPU busy; see matmulKernel.
// Workgroup (wx, wy, b) computes y[b, 16*wy .. 16*wy+16, 16*wx .. 16*wx+16].
// It is the same tiled scheme as denseWGSL (see the comment above it), with
// the tile loads oriented by the transpose flags so that adjacent
// invocations always read adjacent addresses.  Its params are matmulWGSL's.
const matmulSmallWGSL = `
struct Params {
    M: u32,
    K: u32,
    N: u32,
    // Bit 0: TransA, bit 1: TransB, bit 2: Accumulate.
    flags: u32,
    scale: f32,
    // Elements between a's batches, and before its first one; then the same
    // for y.
    aBatch: u32,
    aStart: u32,
    yBatch: u32,
    yStart: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// aTile[ii][kk] = A[b, i0 + ii, k0 + kk]
var<workgroup> aTile: array<array<f32, 17>, 16>;
// bTile[kk][jj] = B[b, k0 + kk, j0 + jj]
var<workgroup> bTile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let M = params.M;
    let K = params.K;
    let N = params.N;
    let transA = (params.flags & 1u) != 0u;
    let transB = (params.flags & 2u) != 0u;
    let accumulate = (params.flags & 4u) != 0u;
    let bat = wid.z;
    let i0 = wid.y * 16u;
    let j0 = wid.x * 16u;
    let aBase = params.aStart + bat * params.aBatch;
    let bBase = bat * K * N;

    var acc = 0.0;
    for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
        if (transA) {
            // A[i, k] is at (k * M + i): walk i with lid.x.
            let i = i0 + lid.x;
            let k = k0 + lid.y;
            var v = 0.0;
            if (i < M && k < K) {
                v = a[aBase + k * M + i];
            }
            aTile[lid.x][lid.y] = v;
        } else {
            // A[i, k] is at (i * K + k): walk k with lid.x.
            let i = i0 + lid.y;
            let k = k0 + lid.x;
            var v = 0.0;
            if (i < M && k < K) {
                v = a[aBase + i * K + k];
            }
            aTile[lid.y][lid.x] = v;
        }
        if (transB) {
            // B[k, j] is at (j * K + k): walk k with lid.x.
            let k = k0 + lid.x;
            let j = j0 + lid.y;
            var v = 0.0;
            if (k < K && j < N) {
                v = b[bBase + j * K + k];
            }
            bTile[lid.x][lid.y] = v;
        } else {
            // B[k, j] is at (k * N + j): walk j with lid.x.
            let k = k0 + lid.y;
            let j = j0 + lid.x;
            var v = 0.0;
            if (k < K && j < N) {
                v = b[bBase + k * N + j];
            }
            bTile[lid.y][lid.x] = v;
        }

        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            acc = acc + aTile[lid.y][kk] * bTile[kk][lid.x];
        }
        workgroupBarrier();
    }

    let i = i0 + lid.y;
    let j = j0 + lid.x;
    if (i < M && j < N) {
        let o = params.yStart + bat * params.yBatch + i * N + j;
        var v = params.scale * acc;
        if (accumulate) {
            v = v + y[o];
        }
        y[o] = v;
    }
}
`

// permuteWGSL permutes axes: for each output element, it decomposes the
// output index by the output shape and dots it with the input strides
// (permuted to output axis order).  Uniform arrays need 16-byte element
// alignment, so the per-axis values are packed into vec4s.
const permuteWGSL = `
struct Params {
    n: u32,
    rank: u32,
    accumulate: u32,
    _pad0: u32,
    shape: array<vec4<u32>, 2>,
    stride: array<vec4<u32>, 2>,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let stride = nwg.x * 256u;
    for (var i = gid.x; i < params.n; i = i + stride) {
        var rest = i;
        var off = 0u;
        for (var d = i32(params.rank) - 1; d >= 0; d = d - 1) {
            let dim = params.shape[d / 4][d % 4];
            off = off + (rest % dim) * params.stride[d / 4][d % 4];
            rest = rest / dim;
        }
        if (params.accumulate != 0u) {
            y[i] = y[i] + x[off];
        } else {
            y[i] = x[off];
        }
    }
}
`

// rowReduceWGSL is shared by the last-axis kernels (softmax, normalize, and
// their gradients).  Each workgroup handles rows wid.x, wid.x + nwg.x, ...,
// of length params.n; its 256 invocations stride through a row, then
// combine their partial results with reduceSum or reduceMax.  The row loop
// bound depends only on the workgroup, so the barriers inside are in
// uniform control flow.
const rowReduceWGSL = `
struct Params {
    rows: u32,
    n: u32,
    eps: f32,
    center: u32,
}

var<workgroup> red: array<f32, 256>;

fn reduceSum(v: f32, lid: u32) -> f32 {
    red[lid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            red[lid] = red[lid] + red[lid + s];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn reduceMax(v: f32, lid: u32) -> f32 {
    red[lid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            red[lid] = max(red[lid], red[lid + s]);
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}
`

// rowKernelWGSL wraps body, which handles row r (with base offset base =
// r * n) as invocation lid, in the row loop.  bindings are as for
// elementwiseWGSL.
func rowKernelWGSL(bindings []string, body string) string {
	src := rowReduceWGSL
	for i, b := range bindings {
		src += fmt.Sprintf("@group(0) @binding(%d) var<storage, %s;\n", i, b)
	}
	src += fmt.Sprintf("@group(0) @binding(%d) var<uniform> params: Params;\n", len(bindings))
	return src + `
@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lidv: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let lid = lidv.x;
    let n = params.n;
    for (var r = wid.x; r < params.rows; r = r + nwg.x) {
        let base = r * n;
` + body + `
    }
}
`
}

var (
	softmaxWGSL = rowKernelWGSL(
		[]string{"read> x: array<f32>", "read_write> y: array<f32>"},
		`        var m = -3.4028234e38;
        for (var i = lid; i < n; i = i + 256u) {
            m = max(m, x[base + i]);
        }
        m = reduceMax(m, lid);
        var s = 0.0;
        for (var i = lid; i < n; i = i + 256u) {
            let e = exp(x[base + i] - m);
            y[base + i] = e;
            s = s + e;
        }
        let inv = 1.0 / reduceSum(s, lid);
        for (var i = lid; i < n; i = i + 256u) {
            y[base + i] = y[base + i] * inv;
        }`)

	softmaxBackpropWGSL = rowKernelWGSL(
		[]string{"read> y: array<f32>", "read> djdy: array<f32>", "read_write> djdx: array<f32>"},
		`        var d = 0.0;
        for (var i = lid; i < n; i = i + 256u) {
            d = d + y[base + i] * djdy[base + i];
        }
        d = reduceSum(d, lid);
        for (var i = lid; i < n; i = i + 256u) {
            djdx[base + i] = djdx[base + i] + y[base + i] * (djdy[base + i] - d);
        }`)

	// normStatsWGSL computes mean (0 unless centering) and rstd for row r.
	// Two passes over the row (mean, then squared deviations) are more
	// accurate than one pass of sum and sum of squares.
	normStatsWGSL = `        var mean = 0.0;
        if (params.center != 0u) {
            var s = 0.0;
            for (var i = lid; i < n; i = i + 256u) {
                s = s + x[base + i];
            }
            mean = reduceSum(s, lid) / f32(n);
        }
        var sq = 0.0;
        for (var i = lid; i < n; i = i + 256u) {
            let dv = x[base + i] - mean;
            sq = sq + dv * dv;
        }
        let rstd = inverseSqrt(reduceSum(sq, lid) / f32(n) + params.eps);
`

	normalizeWGSL = rowKernelWGSL(
		[]string{"read> x: array<f32>", "read_write> y: array<f32>"},
		normStatsWGSL+`        for (var i = lid; i < n; i = i + 256u) {
            y[base + i] = (x[base + i] - mean) * rstd;
        }`)

	// normalizeMulWGSL is normalizeWGSL, times w along the rows.
	normalizeMulWGSL = rowKernelWGSL(
		[]string{"read> x: array<f32>", "read> w: array<f32>", "read_write> y: array<f32>"},
		normStatsWGSL+`        for (var i = lid; i < n; i = i + 256u) {
            y[base + i] = (x[base + i] - mean) * rstd * w[i];
        }`)

	normalizeBackpropWGSL = rowKernelWGSL(
		[]string{"read> x: array<f32>", "read> djdy: array<f32>", "read_write> djdx: array<f32>"},
		normStatsWGSL+`        var sg = 0.0;
        var sgx = 0.0;
        for (var i = lid; i < n; i = i + 256u) {
            let g = djdy[base + i];
            sg = sg + g;
            sgx = sgx + g * (x[base + i] - mean) * rstd;
        }
        var mg = reduceSum(sg, lid) / f32(n);
        let mgx = reduceSum(sgx, lid) / f32(n);
        if (params.center == 0u) {
            mg = 0.0;
        }
        for (var i = lid; i < n; i = i + 256u) {
            let xhat = (x[base + i] - mean) * rstd;
            djdx[base + i] = djdx[base + i] + rstd * (djdy[base + i] - mg - xhat * mgx);
        }`)
)

// rowKernelMaxWorkgroups caps the workgroups the row kernels launch; more
// rows are covered by their row loops.
const rowKernelMaxWorkgroups = 4096

// broadcast runs one of the broadcast elementwise kernels, with bindings
// (a, b, out), where b is broadcast over a and out has a's shape.
func (acc *Accelerator) broadcast(k *kernel, a, b, out tensor.Tensor, outName string) error {
	bufs, err := acc.buffers([]string{"a", "b", outName}, a, b, out)
	if err != nil {
		return err
	}
	if err := tensor.CheckSuffix("b", b, "a", a.Shape()); err != nil {
		return err
	}
	if err := tensor.CheckShape(outName, out, a.Shape()...); err != nil {
		return err
	}
	n, nb := bufs[0].n, bufs[1].n
	if n == 0 {
		return nil
	}
	return acc.run(k, elementwiseGrid(n), bufs, []uint32{uint32(n), uint32(nb)}, false)
}

// Add computes y = a + b elementwise, broadcasting b.
func (acc *Accelerator) Add(a, b, y tensor.Tensor) error {
	if err := tensor.CheckSuffix("b", b, "a", a.Shape()); err != nil {
		return err
	}
	if tensor.Size(a.Shape()) == tensor.Size(b.Shape()) {
		// No repetition, though b may lack leading size-1 dimensions: use
		// the simpler kernel, which needs only the element counts to agree.
		bufs, err := acc.buffers([]string{"a", "b", "y"}, a, b, y)
		if err != nil {
			return err
		}
		if err := tensor.CheckShape("y", y, a.Shape()...); err != nil {
			return err
		}
		if bufs[0].n == 0 {
			return nil
		}
		return acc.run(acc.add, elementwiseGrid(bufs[0].n), bufs, []uint32{uint32(bufs[0].n)}, false)
	}
	return acc.broadcast(acc.addBroadcast, a, b, y, "y")
}

// Mul computes y = a * b elementwise, broadcasting b.
func (acc *Accelerator) Mul(a, b, y tensor.Tensor) error {
	return acc.broadcast(acc.mul, a, b, y, "y")
}

// MulAddInto computes dst += a * b elementwise, broadcasting b.
func (acc *Accelerator) MulAddInto(a, b, dst tensor.Tensor) error {
	return acc.broadcast(acc.mulAddInto, a, b, dst, "dst")
}

// MulSumInto adds the products a * b, summed over the leading dimensions
// that dst lacks, into dst.  See toolbox.Accelerator.
func (acc *Accelerator) MulSumInto(a, b, dst tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"a", "b", "dst"}, a, b, dst)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, a.Shape()...); err != nil {
		return err
	}
	if err := tensor.CheckSuffix("dst", dst, "a", a.Shape()); err != nil {
		return err
	}
	return acc.splitColumnSum(acc.colSumProductPartial, bufs[:2], bufs[2])
}

// splitColumnSum adds the column sums of the inputs, viewed as (rows, out.n)
// matrices, into out, using split partial-sum kernel k.  See split.go.
func (acc *Accelerator) splitColumnSum(k *kernel, inputs []*buffer, out *buffer) error {
	n := out.n
	if n == 0 {
		return nil
	}
	rows := inputs[0].n / n
	tilesX := ceilDiv(n, tileSize)
	maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension)
	if tilesX > maxWG {
		return fmt.Errorf("%s dispatch of %d workgroups exceeds device limit of %d per dimension", k.label, tilesX, maxWG)
	}
	splits, splitRows := sumSplits(rows, tilesX, maxWG)
	return acc.runSplitSum(k, grid{uint32(tilesX), uint32(splits), 1},
		inputs, splits, out,
		uint32(rows), uint32(n), uint32(splitRows))
}

// Activation computes y = f(x) elementwise.
func (acc *Accelerator) Activation(f act.Activation, x, y tensor.Tensor) error {
	if err := f.Check(); err != nil {
		return err
	}
	return acc.elementwise(acc.activation, []string{"x", "y"}, []tensor.Tensor{x, y}, []uint32{uint32(f)}, false)
}

// ActivationBackprop computes djdx += djdy * f'(x) elementwise.
func (acc *Accelerator) ActivationBackprop(f act.Activation, x, djdy, djdx tensor.Tensor) error {
	if err := f.Check(); err != nil {
		return err
	}
	return acc.elementwise(acc.activationBackprop, []string{"x", "djdy", "djdx"}, []tensor.Tensor{x, djdy, djdx}, []uint32{uint32(f)}, false)
}

// MatMul computes a batched matrix product.  See package matmul.
func (acc *Accelerator) MatMul(a, b, y tensor.Tensor, p matmul.Params) error {
	bufs, err := acc.buffers([]string{"a", "b", "y"}, a, b, y)
	if err != nil {
		return err
	}
	g, err := matmul.NewGeometry("a", a.Shape(), "b", b.Shape(), "y", y.Shape(), p)
	if err != nil {
		return err
	}
	if g.Batch*g.M*g.N == 0 {
		return nil
	}
	k, tile := acc.matmulKernel(g.M, g.N, g.Batch)
	wgX, wgY := ceilDiv(g.N, tile), ceilDiv(g.M, tile)
	if err := acc.checkTiles("matmul", wgX, wgY, g.Batch); err != nil {
		return err
	}
	var flags uint32
	if p.TransA {
		flags |= 1
	}
	if p.TransB {
		flags |= 2
	}
	if p.Accumulate {
		flags |= 4
	}
	return acc.run(k, grid{uint32(wgX), uint32(wgY), uint32(g.Batch)}, bufs,
		[]uint32{uint32(g.M), uint32(g.K), uint32(g.N), flags, math.Float32bits(p.EffectiveScale()),
			uint32(g.M * g.K), 0, uint32(g.M * g.N), 0}, false)
}

// Permute rearranges the axes of x into y.  See toolbox.Accelerator.
func (acc *Accelerator) Permute(x, y tensor.Tensor, perm []int, accumulate bool) error {
	bufs, err := acc.buffers([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	outShape, err := tensor.PermuteShape(x.Shape(), perm)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("y", y, outShape...); err != nil {
		return err
	}
	n := bufs[1].n
	if n == 0 {
		return nil
	}
	// Params: n, rank, accumulate, pad, shape[8], stride[8].
	params := make([]uint32, 4+2*tensor.MaxPermuteRank)
	params[0], params[1] = uint32(n), uint32(len(perm))
	if accumulate {
		params[2] = 1
	}
	xStrides := tensor.Strides(x.Shape())
	for d, p := range perm {
		params[4+d] = uint32(outShape[d])
		params[4+tensor.MaxPermuteRank+d] = uint32(xStrides[p])
	}
	return acc.run(acc.permute, elementwiseGrid(n), bufs, params, false)
}

// rowKernel runs one of the last-axis kernels over tensors ts, which must
// all have the same shape, of rank at least 1.
func (acc *Accelerator) rowKernel(k *kernel, names []string, ts []tensor.Tensor, eps float32, center bool) error {
	bufs, err := acc.buffers(names, ts...)
	if err != nil {
		return err
	}
	for i := 1; i < len(ts); i++ {
		if err := tensor.CheckShape(names[i], ts[i], ts[0].Shape()...); err != nil {
			return err
		}
	}
	s := ts[0].Shape()
	if len(s) == 0 {
		return fmt.Errorf("%s must have rank at least 1", names[0])
	}
	return acc.runRows(k, bufs, s[len(s)-1], bufs[0].n, eps, center)
}

// runRows runs one of the last-axis kernels over size elements in rows of
// n, with bindings bufs.
func (acc *Accelerator) runRows(k *kernel, bufs []*buffer, n, size int, eps float32, center bool) error {
	if n == 0 || size == 0 {
		return nil
	}
	rows := size / n
	var c uint32
	if center {
		c = 1
	}
	return acc.run(k, grid{uint32(min(rows, rowKernelMaxWorkgroups)), 1, 1}, bufs,
		[]uint32{uint32(rows), uint32(n), math.Float32bits(eps), c}, false)
}

// Softmax computes y = softmax(x) over the last axis.
func (acc *Accelerator) Softmax(x, y tensor.Tensor) error {
	return acc.rowKernel(acc.softmax, []string{"x", "y"}, []tensor.Tensor{x, y}, 0, false)
}

// SoftmaxBackprop adds the gradient with respect to a Softmax's input into
// djdx.  See toolbox.Accelerator.
func (acc *Accelerator) SoftmaxBackprop(y, djdy, djdx tensor.Tensor) error {
	return acc.rowKernel(acc.softmaxBackprop, []string{"y", "djdy", "djdx"}, []tensor.Tensor{y, djdy, djdx}, 0, false)
}

// Normalize applies LayerNorm (center) or RMSNorm over the last axis,
// without an affine transform.  See toolbox.Accelerator.
func (acc *Accelerator) Normalize(x, y tensor.Tensor, eps float32, center bool) error {
	return acc.rowKernel(acc.normalize, []string{"x", "y"}, []tensor.Tensor{x, y}, eps, center)
}

// NormalizeMul computes y = Normalize(x) * w, with w a vector along x's
// last axis, in one dispatch.  See autograd.Inferrer, which uses it for
// RMSNorm and LayerNorm's scale.
func (acc *Accelerator) NormalizeMul(x, w, y tensor.Tensor, eps float32, center bool) error {
	bufs, err := acc.buffers([]string{"x", "w", "y"}, x, w, y)
	if err != nil {
		return err
	}
	s := x.Shape()
	if len(s) == 0 {
		return fmt.Errorf("x must have rank at least 1")
	}
	if err := tensor.CheckShape("y", y, s...); err != nil {
		return err
	}
	n := s[len(s)-1]
	if tensor.Size(w.Shape()) != n {
		return fmt.Errorf("w has shape %v, want %d elements, as x's last axis", w.Shape(), n)
	}
	return acc.runRows(acc.normalizeMul, bufs, n, bufs[0].n, eps, center)
}

// NormalizeBackprop adds the gradient with respect to a Normalize's input
// into djdx.  See toolbox.Accelerator.
func (acc *Accelerator) NormalizeBackprop(x, djdy, djdx tensor.Tensor, eps float32, center bool) error {
	return acc.rowKernel(acc.normalizeBackprop, []string{"x", "djdy", "djdx"}, []tensor.Tensor{x, djdy, djdx}, eps, center)
}
