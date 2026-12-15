package wgpuops

import (
	"fmt"
	"strings"
)

// denseBigWGSL is denseWGSL with much bigger tiles, which Dense uses for
// every w but a block-quantized one it can't decode first.  denseWGSL's
// invocations each compute one output, and so read two elements of
// workgroup memory for each multiply-add, which limits it to a small
// fraction of what a GPU can do (about 0.25 TFLOPS on an Apple M5 Pro).
// Here each invocation computes a denseBigTM x denseBigTN block of outputs,
// and so reads denseBigTM + denseBigTN elements for denseBigTM*denseBigTN
// multiply-adds (about 2.4 TFLOPS there, with 8x8 blocks).
//
// A 16x16 workgroup computes a denseBigRows x denseBigCols tile of a,
// walking i in steps of 16.  At each step it loads the tile's rows of x and
// w into workgroup memory, transposed so that i is the outer index; there,
// invocation (lx, ly) reads rows ly, ly+16, ... of x and lx, lx+16, ... of w,
// which are the same address for all of a row of invocations, and adjacent
// addresses across it.  Its outputs are strided the same way, so adjacent
// invocations write adjacent addresses of a.  So that the transposing
// stores don't all land in the same memory bank, row ii of a tile holds its
// column c at c ^ ii, which swaps columns within each group of 16; reads
// along a row of invocations are still of adjacent addresses, permuted.
// (Padding the rows instead would take more than the 16 KiB of workgroup
// memory that WebGPU guarantees.)
//
// A workgroup computes denseBigRows rows of a even if x has fewer, but it
// reads each element of w once per tile of rows rather than once per 16
// rows, which matters more: even for 8 rows of x (fewer go to the gemv
// kernels), denseBigWGSL beats denseWGSL.
//
// It reads w only as w[wo * I + i] (denseWRead), and declares w as
// denseWGSL does, so w16Variant makes its 16-bit and 8-bit variants.
var denseBigWGSL = denseBigSource(denseBigTM, denseBigTN)

// The block of outputs computed by each invocation of denseBigWGSL and
// matmulWGSL.  denseBigTN must be a multiple of 4, and the blocks square,
// as matmulKernel assumes.  On an Apple M5 Pro, 8x8 is about 1.45 times as
// fast as 4x4, and 8x4 and 4x8 are in between.
const (
	denseBigTM   = 8
	denseBigTN   = denseBigTM
	denseBigRows = 16 * denseBigTM
	denseBigCols = 16 * denseBigTN
)

// denseBigSource returns the source of denseBigWGSL for blocks of tm x tn
// outputs per invocation.
func denseBigSource(tm, tn int) string {
	if tn%4 != 0 {
		panic(fmt.Sprintf("denseBigSource: tn = %d isn't a multiple of 4", tn))
	}
	rows, cols := 16*tm, 16*tn
	nv := tn / 4 // vec4s of outputs per row of a block
	var b strings.Builder
	p := func(format string, args ...any) { fmt.Fprintf(&b, format, args...) }

	p(`struct Params {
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

// xTile[ii * %[1]d + (bb ^ ii)] = x[row0 + bb, i0 + ii]
var<workgroup> xTile: array<f32, %[3]d>;
// wTile[ii * %[2]d + (oo ^ ii)] = w[col0 + oo, i0 + ii]
var<workgroup> wTile: array<f32, %[4]d>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Row tile index; see "Large grids" in shaders.go.
    let ty = wid.y + wid.z * nwg.y;
    let B = params.B;
    let I = params.I;
    let O = params.O;
    let row0 = ty * %[5]du;
    let col0 = wid.x * %[6]du;

    // Loading, invocation li reads i0 + li %% 16 of rows li / 16, li / 16 + 16, ...,
    // so adjacent invocations read adjacent addresses.
    let lk = li %% 16u;
    let lr = li / 16u;

    var acc: array<vec4<f32>, %[7]d>;
    for (var i0 = 0u; i0 < I; i0 = i0 + 16u) {
        let i = i0 + lk;
`, rows, cols, 16*rows, 16*cols, rows, cols, tm*nv)

	for r := range tm {
		p(`        {
            let xb = row0 + lr + %[1]du;
            var xv = 0.0;
            if (xb < B && i < I) {
                xv = x[xb * I + i];
            }
            xTile[lk * %[2]du + %[1]du + (lr ^ lk)] = xv;
        }
`, 16*r, rows)
	}
	for r := range tn {
		p(`        {
            let wo = col0 + lr + %[1]du;
            var wv = 0.0;
            if (wo < O && i < I) {
                wv = w[wo * I + i];
            }
            wTile[lk * %[2]du + %[1]du + (lr ^ lk)] = wv;
        }
`, 16*r, cols)
	}
	p(`
        workgroupBarrier();
        for (var ii = 0u; ii < 16u; ii = ii + 1u) {
            let xo = ii * %[1]du + (lid.y ^ ii);
            let wo = ii * %[2]du + (lid.x ^ ii);
`, rows, cols)
	for v := range nv {
		p("            let w%d = vec4<f32>(wTile[wo + %du], wTile[wo + %du], wTile[wo + %du], wTile[wo + %du]);\n",
			v, 16*(4*v), 16*(4*v+1), 16*(4*v+2), 16*(4*v+3))
	}
	for r := range tm {
		p("            let x%d = xTile[xo + %du];\n", r, 16*r)
		for v := range nv {
			p("            acc[%d] = fma(vec4<f32>(x%d), w%d, acc[%d]);\n", r*nv+v, r, v, r*nv+v)
		}
	}
	p(`        }
        workgroupBarrier();
    }

`)
	for r := range tm {
		p(`    {
        let b = row0 + lid.y + %du;
        if (b < B) {
`, 16*r)
		for c := range tn {
			p(`            {
                let o = col0 + lid.x + %du;
                if (o < O) {
                    a[b * O + o] = acc[%d][%d] + bias[o];
                }
            }
`, 16*c, r*nv+c/4, c%4)
		}
		p("        }\n    }\n")
	}
	p("}\n")
	return b.String()
}

var (
	denseBigF16WGSL  = w16Variant(denseBigWGSL, loadF16WGSL, denseWRead)
	denseBigBF16WGSL = w16Variant(denseBigWGSL, loadBF16WGSL, denseWRead)
	denseBigF8WGSL   = w16Variant(denseBigWGSL, loadF8E4M3WGSL, denseWRead)
)
