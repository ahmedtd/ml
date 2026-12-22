package wgpuops

import (
	"fmt"
	"strings"
)

// matmulWGSL computes a batched matrix product; see package matmul.  It
// has denseBigWGSL's tiles: a 16x16 workgroup computes a denseBigRows x
// denseBigCols tile of a batch of y, each invocation a block of denseBigTM x
// denseBigTN of it, from tiles of A and B in workgroup memory held as
// denseBigWGSL holds x's and w's (k outer, columns swizzled).  Workgroup
// (wx, wy, b) computes y[b, denseBigRows*wy ..., denseBigCols*wx ...].
// Even for a single row of A, that's faster than 16x16 tiles of y, as
// denseWGSL has: the rows of y it computes in vain cost less than reading
// all of B for each 16 columns.
//
// How a tile is loaded depends on which of its operand's indices is
// contiguous.  If it's k, as for A untransposed and B transposed, it's
// loaded as denseBigWGSL loads x and w: adjacent invocations read adjacent
// k.  If it's the tile's other index, adjacent invocations read adjacent
// rows (of A) or columns (of B) instead, 256 / denseBigRows (or
// denseBigCols) values of k at a time.
var matmulWGSL = matmulSource(denseBigTM, denseBigTN)

// matmulSource returns the source of matmulWGSL for blocks of tm x tn
// outputs per invocation.
func matmulSource(tm, tn int) string {
	rows, cols := 16*tm, 16*tn
	if tn%4 != 0 || 256%rows != 0 || 256%cols != 0 {
		panic(fmt.Sprintf("matmulSource: can't make blocks of %dx%d", tm, tn))
	}
	nv := tn / 4
	var b strings.Builder
	p := func(format string, args ...any) { fmt.Fprintf(&b, format, args...) }

	p(`struct Params {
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

// aTile[kk * %[1]d + (ii ^ kk)] = A[b, i0 + ii, k0 + kk]
var<workgroup> aTile: array<f32, %[3]d>;
// bTile[kk * %[2]d + (jj ^ kk)] = B[b, k0 + kk, j0 + jj]
var<workgroup> bTile: array<f32, %[4]d>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let M = params.M;
    let K = params.K;
    let N = params.N;
    let transA = (params.flags & 1u) != 0u;
    let transB = (params.flags & 2u) != 0u;
    let accumulate = (params.flags & 4u) != 0u;
    let bat = wid.z;
    let i0 = wid.y * %[5]du;
    let j0 = wid.x * %[6]du;
    let aBase = params.aStart + bat * params.aBatch;
    let bBase = bat * K * N;

    // Loading along k, invocation li reads k0 + li %% 16 of rows (or
    // columns) li / 16, li / 16 + 16, ...
    let lk = li %% 16u;
    let lr = li / 16u;

    var acc: array<vec4<f32>, %[7]d>;
    for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
`, rows, cols, 16*rows, 16*cols, rows, cols, tm*nv)

	// loadAlongK loads a tile whose operand has k contiguous; loadAcross
	// loads one whose operand has the tile's other index contiguous.  idx
	// is the operand's index expression, in terms of t (the tile's row or
	// column) and k.
	loadAlongK := func(tile, src, bound, idx string, size int) {
		for r := range size / 16 {
			p(`            {
                let t = %[6]s + lr + %[1]du;
                let k = k0 + lk;
                var v = 0.0;
                if (t < %[2]s && k < K) {
                    v = %[3]s[%[4]s];
                }
                %[5]s[lk * %[7]du + %[1]du + (lr ^ lk)] = v;
            }
`, 16*r, bound, src, idx, tile, map[string]string{"aTile": "i0", "bTile": "j0"}[tile], size)
		}
	}
	loadAcross := func(tile, src, bound, idx string, size int) {
		per := 256 / size
		p(`            let tt = li %% %[1]du;
`, size)
		for r := range 16 / per {
			p(`            {
                let kk = li / %[1]du + %[2]du;
                let t = %[7]s + tt;
                let k = k0 + kk;
                var v = 0.0;
                if (t < %[3]s && k < K) {
                    v = %[4]s[%[5]s];
                }
                %[6]s[kk * %[1]du + (tt ^ kk)] = v;
            }
`, size, per*r, bound, src, idx, tile, map[string]string{"aTile": "i0", "bTile": "j0"}[tile])
		}
	}
	p("        if (transA) {\n")
	loadAcross("aTile", "a", "M", "aBase + k * M + t", rows)
	p("        } else {\n")
	loadAlongK("aTile", "a", "M", "aBase + t * K + k", rows)
	p("        }\n        if (transB) {\n")
	loadAlongK("bTile", "b", "N", "bBase + t * K + k", cols)
	p("        } else {\n")
	loadAcross("bTile", "b", "N", "bBase + k * N + t", cols)
	p(`        }

        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let ao = kk * %[1]du + (lid.y ^ kk);
            let bo = kk * %[2]du + (lid.x ^ kk);
`, rows, cols)
	for v := range nv {
		p("            let b%d = vec4<f32>(bTile[bo + %du], bTile[bo + %du], bTile[bo + %du], bTile[bo + %du]);\n",
			v, 16*(4*v), 16*(4*v+1), 16*(4*v+2), 16*(4*v+3))
	}
	for r := range tm {
		p("            let a%d = aTile[ao + %du];\n", r, 16*r)
		for v := range nv {
			p("            acc[%d] = fma(vec4<f32>(a%d), b%d, acc[%d]);\n", r*nv+v, r, v, r*nv+v)
		}
	}
	p(`        }
        workgroupBarrier();
    }

    let yBase = params.yStart + bat * params.yBatch;
`)
	for r := range tm {
		p(`    {
        let i = i0 + lid.y + %du;
        if (i < M) {
`, 16*r)
		for c := range tn {
			p(`            {
                let j = j0 + lid.x + %du;
                if (j < N) {
                    let o = yBase + i * N + j;
                    var v = params.scale * acc[%d][%d];
                    if (accumulate) {
                        v = v + y[o];
                    }
                    y[o] = v;
                }
            }
`, 16*c, r*nv+c/4, c%4)
		}
		p("        }\n    }\n")
	}
	p("}\n")
	return b.String()
}

// matmulMinTiles is the fewest of matmulWGSL's tiles of output for which
// matmulKernel picks it, rather than matmulSmallWGSL.  With fewer, some of
// the GPU's cores go idle: on an Apple M5 Pro (16 cores), matmulSmallWGSL
// is faster for a product of 8 or 16 tiles, such as attention's product
// with v for a token of Qwen3 (8 heads of keys, 128 wide), and matmulWGSL
// for 32 or more.
const matmulMinTiles = 32

// matmulKernel returns the kernel for a batch of products of M x N, and the
// edge length of its tiles of output.
func (acc *Accelerator) matmulKernel(M, N, batch int) (*kernel, int) {
	if ceilDiv(M, denseBigRows)*ceilDiv(N, denseBigCols)*batch < matmulMinTiles {
		return acc.matmulSmall, tileSize
	}
	return acc.matmul, denseBigRows
}

// checkTiles verifies that a grid fits the device's limits.
func (acc *Accelerator) checkTiles(label string, x, y, z int) error {
	if maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension); max(x, y, z) > maxWG {
		return fmt.Errorf("%s dispatch of %dx%dx%d workgroups exceeds device limit of %d per dimension", label, x, y, z, maxWG)
	}
	return nil
}
