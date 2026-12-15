package wgpuops

import (
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// gemvQuant32WGSL is gemvQuantWGSL for the K-quant formats, Q4_K and Q6_K,
// whose blocks are 256 values, rewritten to read w at nearly the rate the
// GPU's memory allows.  gemvQuantWGSL's threads each decode 8 values at a
// time, which costs them the block's scales again for each 8, and in Q4_K
// reads each byte twice, its low nibble for one thread and its high for
// another: it's limited by its loads, not by memory.
//
// Here each thread decodes a piece of 32 values at a time, t of the row's
// I/32: 4 runs of 8 consecutive values, with a scale (and, in Q4_K, a min)
// per run, all from the same bytes of the block (see decode32).  A piece
// reads 4 words of a Q4_K block's nibbles, and its header once, so twice
// the values for each load as before, and none twice.
//
// lanes threads share each set of rows, rows of them each (so that each
// load of x serves rows rows of w), and a workgroup of 256 threads computes
// 256/lanes such sets.  So a small matrix, such as a key projection of 512
// rows, still has enough workgroups to keep the GPU busy.  The threads sum
// their parts of a set's features through workgroup memory.
// gemvQuant32Lanes and gemvQuant32Rows are the lanes and rows of
// gemvQuant32WGSL.  On an Apple M5 Pro, 8 lanes, a block's pieces, are
// best: the products of a step of Gemma 4 12B take 42 ms, 64 ms with 64
// lanes, and 90 with 128.  Two rows are about as fast as one, and four much
// slower.
const (
	gemvQuant32Lanes            = 8
	gemvQuant32Rows             = 1
	gemvQuant32RowsPerWorkgroup = 256 / gemvQuant32Lanes * gemvQuant32Rows
)

func gemvQuant32WGSL(dtype tensor.DType, lanes, rows int) string {
	decode, ok := gemvDecoders32[dtype]
	if !ok {
		panic(fmt.Sprintf("gemvQuant32WGSL: no decoder for %v", dtype))
	}
	if 256%lanes != 0 || lanes&(lanes-1) != 0 {
		panic(fmt.Sprintf("gemvQuant32WGSL: lanes = %d doesn't divide 256", lanes))
	}
	var b strings.Builder
	p := func(format string, args ...any) { fmt.Fprintf(&b, format, args...) }
	p(`struct Params {
    B: u32,
    I: u32,
    O: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> a: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
%s
// wWord reads the 4 bytes of w from byte k, which must be even.
fn wWord(k: u32) -> u32 {
    let i = k >> 2u;
    let sh = 8u * (k & 2u);
    // Shifting by 32 - sh in two steps gives 0 for sh = 0.
    return (w[i] >> sh) | ((w[i + 1u] << 1u) << (31u - sh));
}

// nibbles splits a word's low (or, with sh = 4, high) nibbles into a vec4,
// the first byte's in x.
fn nibbles(u: u32, sh: u32) -> vec4<u32> {
    return (vec4<u32>(u) >> vec4<u32>(sh, sh + 8u, sh + 16u, sh + 24u)) & vec4<u32>(0xfu);
}

// Piece is 32 values of w: run r is v[2r] then v[2r + 1], each value times
// d[r], less m[r].
struct Piece {
    v: array<vec4<f32>, 8>,
    d: vec4<f32>,
    m: vec4<f32>,
}
%s
// partial[t][b] is thread t's part of a feature's sum for row b of x.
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
    let lane = lid.x %% %[3]du;
    // The threads compute features o0 to o0 + %[4]d.  Those past O compute
    // O - 1's again, but don't write it.
    let o0 = ((wid.x + wid.y * nwg.x) * %[5]du + lid.x / %[3]du) * %[6]du;
    // The first block of each row.
    let nb = I / 256u;
`, quantWGSL, decode, lanes, rows-1, 256/lanes, rows)
	for r := range rows {
		p("    let rb%d = min(o0 + %du, O - 1u) * nb;\n", r, r)
	}
	p("\n    // acc[r][b] is the thread's part of feature o0 + r's sum for row b of x.\n")
	p("    var acc: array<array<f32, 4>, %d>;\n", rows)
	p(`    if (o0 < O) {
        let T = I / 32u;
        for (var t = lane; t < T; t = t + %du) {
`, lanes)
	for r := range rows {
		p("            let p%d = decode32(rb%d, t);\n", r, r)
	}
	p(`            let rs = runStarts(t) / 4u;
            for (var b = 0u; b < B; b = b + 1u) {
                let xb = b * I / 4u;
`)
	for k := range 4 {
		p("                let x%[1]da = x[xb + rs[%[1]d]];\n                let x%[1]db = x[xb + rs[%[1]d] + 1u];\n", k)
	}
	p("                let sx = vec4<f32>(dot(x0a + x0b, vec4<f32>(1.0)), dot(x1a + x1b, vec4<f32>(1.0)), dot(x2a + x2b, vec4<f32>(1.0)), dot(x3a + x3b, vec4<f32>(1.0)));\n")
	for r := range rows {
		var terms []string
		for k := range 4 {
			terms = append(terms, fmt.Sprintf("dot(p%[1]d.v[%[2]d], x%[3]da) + dot(p%[1]d.v[%[4]d], x%[3]db)", r, 2*k, k, 2*k+1))
		}
		p("                acc[%[1]d][b] = acc[%[1]d][b] + dot(p%[1]d.d, vec4<f32>(%[2]s)) - dot(p%[1]d.m, sx);\n", r, strings.Join(terms, ", "))
	}
	p(`            }
        }
    }
    let lane0 = lid.x - lane;
    for (var r = 0u; r < %[1]du; r = r + 1u) {
        for (var b = 0u; b < 4u; b = b + 1u) {
            partial[lid.x][b] = acc[r][b];
        }
        workgroupBarrier();
        for (var s = %[2]du; s > 0u; s = s >> 1u) {
            if (lane < s) {
                for (var b = 0u; b < 4u; b = b + 1u) {
                    partial[lid.x][b] = partial[lid.x][b] + partial[lid.x + s][b];
                }
            }
            workgroupBarrier();
        }
        let o = o0 + r;
        if (lane == 0u && o < O) {
            for (var b = 0u; b < B; b = b + 1u) {
                a[b * O + o] = partial[lane0][b] + bias[o];
            }
        }
        workgroupBarrier();
    }
}
`, rows, lanes/2)
	return b.String()
}

// The decode32 and runStarts functions of gemvQuant32WGSL, by format.
// decode32(rb, t) decodes piece t of the row whose first block is rb, and
// runStarts(t) gives the offsets of its 4 runs in the row.  A block is 8
// pieces.
var gemvDecoders32 = map[tensor.DType]string{
	// A Q4_K block is 4 words: d and dmin, then 12 bytes of 6-bit scales and
	// mins for its 8 sub-blocks of 32; then 32 words of nibbles, 8 for each
	// pair of sub-blocks, s = 2c and s + 1, whose values are the low and high
	// nibbles of the same bytes.  Piece (c, h) is the 16 bytes h of pair c:
	// runs of values 16h to 16h + 15 of sub-block 2c, then of 2c + 1.
	tensor.Q4_K: `
// scaleMin returns sub-block s's scale and min, from the block's words 1 to
// 3.  It doesn't branch, since a block's threads take both kinds of s.
fn scaleMin(s: u32, w0: u32, w1: u32, w2: u32) -> vec2<f32> {
    let sh = 8u * (s & 3u);
    let a = w0 >> sh;
    let b = w1 >> sh;
    let c = w2 >> sh;
    let first = vec2<u32>(a & 63u, b & 63u);
    let last = vec2<u32>((c & 0xfu) | (((a >> 6u) & 3u) << 4u), ((c >> 4u) & 0xfu) | (((b >> 6u) & 3u) << 4u));
    return vec2<f32>(select(first, last, s >= 4u));
}

fn decode32(rb: u32, t: u32) -> Piece {
    let base = (rb + (t >> 3u)) * 36u;
    let c = (t >> 1u) & 3u;
    let h = t & 1u;
    let dm = unpack2x16float(w[base]);
    let w0 = w[base + 1u];
    let w1 = w[base + 2u];
    let w2 = w[base + 3u];
    let sm0 = scaleMin(2u * c, w0, w1, w2);
    let sm1 = scaleMin(2u * c + 1u, w0, w1, w2);
    let k = base + 4u + 8u * c + 4u * h;
    let q0 = w[k];
    let q1 = w[k + 1u];
    let q2 = w[k + 2u];
    let q3 = w[k + 3u];
    var p: Piece;
    p.v[0] = vec4<f32>(nibbles(q0, 0u));
    p.v[1] = vec4<f32>(nibbles(q1, 0u));
    p.v[2] = vec4<f32>(nibbles(q2, 0u));
    p.v[3] = vec4<f32>(nibbles(q3, 0u));
    p.v[4] = vec4<f32>(nibbles(q0, 4u));
    p.v[5] = vec4<f32>(nibbles(q1, 4u));
    p.v[6] = vec4<f32>(nibbles(q2, 4u));
    p.v[7] = vec4<f32>(nibbles(q3, 4u));
    let d0 = dm.x * sm0.x;
    let d1 = dm.x * sm1.x;
    let m0 = dm.y * sm0.y;
    let m1 = dm.y * sm1.y;
    p.d = vec4<f32>(d0, d0, d1, d1);
    p.m = vec4<f32>(m0, m0, m1, m1);
    return p;
}

fn runStarts(t: u32) -> vec4<u32> {
    let r = 256u * (t >> 3u) + 64u * ((t >> 1u) & 3u) + 16u * (t & 1u);
    return vec4<u32>(r, r + 8u, r + 32u, r + 40u);
}
`,
	// A Q6_K block is 210 bytes: 128 of low nibbles (ql), 64 of high 2-bit
	// pairs (qh), 16 int8 scales of 16 values each, and d.  Each half h of
	// 128 values takes 64 bytes of ql, 32 of qh, and 8 scales: its value l
	// + 32i (i < 4, l < 32) has the low or high nibble (i >= 2) of ql byte
	// l + 32(i & 1), and bits 2i of qh byte l.  Piece (h, g) is l from 8g to
	// 8g + 7, for each i.  Blocks start at even bytes, not always words.
	tensor.Q6_K: `
// six makes 4 values from words of ql (shifted by ls) and qh (by hs).
fn six(l: u32, ls: u32, h: u32, hs: u32) -> vec4<f32> {
    let lo = (vec4<u32>(l) >> vec4<u32>(ls, ls + 8u, ls + 16u, ls + 24u)) & vec4<u32>(0xfu);
    let hi = (vec4<u32>(h) >> vec4<u32>(hs, hs + 8u, hs + 16u, hs + 24u)) & vec4<u32>(3u);
    return vec4<f32>(lo | (hi << vec4<u32>(4u)));
}

fn decode32(rb: u32, t: u32) -> Piece {
    let base = (rb + (t >> 3u)) * 210u;
    let h = (t >> 2u) & 1u;
    let l0 = 8u * (t & 3u);
    let kl = base + 64u * h + l0;
    let a0 = wWord(kl);
    let a1 = wWord(kl + 4u);
    let b0 = wWord(kl + 32u);
    let b1 = wWord(kl + 36u);
    let kh = base + 128u + 32u * h + l0;
    let h0 = wWord(kh);
    let h1 = wWord(kh + 4u);
    var p: Piece;
    p.v[0] = six(a0, 0u, h0, 0u);
    p.v[1] = six(a1, 0u, h1, 0u);
    p.v[2] = six(b0, 0u, h0, 2u);
    p.v[3] = six(b1, 0u, h1, 2u);
    p.v[4] = six(a0, 4u, h0, 4u);
    p.v[5] = six(a1, 4u, h1, 4u);
    p.v[6] = six(b0, 4u, h0, 6u);
    p.v[7] = six(b1, 4u, h1, 6u);
    let d = wHalf(base + 208u);
    let ks = base + 192u + 8u * h + (l0 >> 4u);
    p.d = d * vec4<f32>(wInt8(ks), wInt8(ks + 2u), wInt8(ks + 4u), wInt8(ks + 6u));
    // The values are stored plus 32.
    p.m = 32.0 * p.d;
    return p;
}

fn runStarts(t: u32) -> vec4<u32> {
    let r = 256u * (t >> 3u) + 128u * ((t >> 2u) & 1u) + 8u * (t & 3u);
    return vec4<u32>(r, r + 32u, r + 64u, r + 96u);
}
`,
}
