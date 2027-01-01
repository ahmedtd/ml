// Dense with at most GEMV_MAX_ROWS rows of x, as when a language model
// generates a token at a time.  That's a matrix-vector product, which is
// limited by reading w, so the threads that share an output feature read its
// row of w together, in order.
//
// Threadgroups have 256 threads: 8 SIMD-groups of 32.  Kernels are templates of
// the most rows of x they handle, N, since keeping sums for more is slower.

struct Params { uint B, I, O; };

#define GEMV_ARGS \
	device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
	device const float* bias [[buffer(2)]], device float* y [[buffer(3)]], constant Params& p [[buffer(4)]], \
	uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], \
	uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// Formats without blocks: each SIMD-group computes one feature.

template <typename W, uint N>
inline void gemvRun(device const float* x, device const uchar* w, device const float* bias, device float* y,
		constant Params& p, uint group, uint sg, uint lane) {
	const uint o = group * GEMV_ROWS_PER_GROUP + sg;
	if (o >= p.O) return;
	const uint B = N == 1 ? 1 : p.B, base = o * p.I;
	float acc[N] = {0};
	// Four elements of the row at a time, then the rest.
	const uint I4 = p.I & ~3u;
	for (uint i = lane * 4; i < I4; i += 128) {
		const float4 v = W::load4(w, base + i);
		for (uint b = 0; b < B; b++) acc[b] += dot(float4(*(device const packed_float4*)(x + b * p.I + i)), v);
	}
	for (uint i = I4 + lane; i < p.I; i += 32) {
		const float v = W::load(w, base + i);
		for (uint b = 0; b < B; b++) acc[b] += x[b * p.I + i] * v;
	}
	for (uint b = 0; b < B; b++) {
		const float s = simd_sum(acc[b]);
		if (lane == 0) y[b * p.O + o] = s + bias[o];
	}
}

template <typename W>
kernel void gemv(GEMV_ARGS) {
	const uint group = tg.x + tg.y * ntg.x;
	if (p.B == 1) {
		gemvRun<W, 1>(x, w, bias, y, p, group, sg, lane);
	} else {
		gemvRun<W, GEMV_MAX_ROWS>(x, w, bias, y, p, group, sg, lane);
	}
}

KERNEL("gemv", gemv<F32>)
KERNEL("gemv_f16", gemv<F16>)
KERNEL("gemv_bf16", gemv<BF16>)
KERNEL("gemv_f8", gemv<F8>)

// Block-quantized formats, decoded several values at a time, so as to read a
// block's scales once for all of them.  I is a whole number of blocks.
//
// Q8_0 and F8B128 are decoded 8 values at a time, all with one scale.  Each
// SIMD-group computes 4 features, so that each read of x serves 4 rows of w:
// otherwise x would be read from the cache far more than w from memory.

// Eight is 8 values of w, each times d.
struct Eight { float4 a, b; float d; };

// eight decodes group g of 8 values of the row whose first element is j0.
template <typename W>
Eight eight(device const uchar* w, uint j0, uint g);

template <>
inline Eight eight<Q8_0>(device const uchar* w, uint j0, uint g) {
	device const uchar* b = w + ((j0 >> 5) + (g >> 2)) * 34;
	device const packed_char4* v = (device const packed_char4*)(b + 2 + 8 * (g & 3));
	return {float4(char4(v[0])), float4(char4(v[1])), float(*(device const half*)b)};
}

template <>
inline Eight eight<F8B128>(device const uchar* w, uint j0, uint g) {
	const uint j = j0 + 8 * g;
	device const uchar* b = w + (j >> 7) * 132;
	device const uchar4* v = (device const uchar4*)(b + 4 + (j & 127));
	return {f8(uchar4(v[0])), f8(uchar4(v[1])), *(device const float*)b};
}

template <typename W, uint N>
inline void gemvEightRun(device const float* x, device const uchar* w, device const float* bias, device float* y,
		constant Params& p, uint group, uint sg, uint lane) {
	// Features past O compute O - 1's again, but don't write it.
	const uint o0 = group * GEMV_QUANT_ROWS_PER_GROUP + 4 * sg;
	if (o0 >= p.O) return;
	const uint B = N == 1 ? 1 : p.B;
	float4 acc[N] = {float4(0)};
	for (uint g = lane; g < p.I / 8; g += 32) {
		Eight v[4];
		#pragma unroll
		for (uint r = 0; r < 4; r++) v[r] = eight<W>(w, min(o0 + r, p.O - 1) * p.I, g);
		for (uint b = 0; b < B; b++) {
			device const float4* xs = (device const float4*)(x + b * p.I + 8 * g);
			const float4 xa = xs[0], xb = xs[1];
			#pragma unroll
			for (uint r = 0; r < 4; r++) acc[b][r] += v[r].d * (dot(xa, v[r].a) + dot(xb, v[r].b));
		}
	}
	for (uint b = 0; b < B; b++) {
		const float4 s = simd_sum(acc[b]);
		if (lane == 0) {
			for (uint r = 0; r < 4 && o0 + r < p.O; r++) y[b * p.O + o0 + r] = s[r] + bias[o0 + r];
		}
	}
}

template <typename W>
kernel void gemvEight(GEMV_ARGS) {
	const uint group = tg.x + tg.y * ntg.x;
	if (p.B == 1) {
		gemvEightRun<W, 1>(x, w, bias, y, p, group, sg, lane);
	} else {
		gemvEightRun<W, GEMV_MAX_ROWS>(x, w, bias, y, p, group, sg, lane);
	}
}

KERNEL("gemv_Q8_0", gemvEight<Q8_0>)
KERNEL("gemv_F8B128", gemvEight<F8B128>)

// The K-quants, Q4_K and Q6_K, whose blocks are 256 values, are decoded a piece
// of 32 values at a time: 4 runs of 8 consecutive values, with a scale and a
// min for each run, all from the same bytes of the block.  Each feature has 8
// threads, a block's pieces, so that even a small matrix has enough
// threadgroups to keep the GPU busy.  On an M5 Pro, more threads for each are
// much slower.

// Piece is 32 values of w: run r is v[2r] then v[2r + 1], each times d[r], less
// m[r], and starts at element start[r] of the row.
struct Piece { float4 v[8]; float4 d, m; uint4 start; };

// piece decodes piece t of the row whose first block is rb.
template <typename W>
Piece piece(device const uchar* w, uint rb, uint t);

// scaleMin returns sub-block s's 6-bit scale and min, from words 1 to 3 of a
// Q4_K block, h.  It doesn't branch, since a block's threads take both kinds of
// s.
inline float2 scaleMin(uint s, uint3 h) {
	const uint3 v = h >> (8 * (s & 3));
	const uint2 first = v.xy & 63;
	const uint2 last = uint2(v.z & 0xf, (v.z >> 4) & 0xf) | (((v.xy >> 6) & 3) << 4);
	return float2(select(first, last, s >= 4));
}

// A Q4_K block is 4 words: d and dmin, then 12 bytes of 6-bit scales and mins
// for its 8 sub-blocks of 32; then 128 bytes of nibbles, 32 for each pair of
// sub-blocks, 2c and 2c + 1, whose values are the low and high nibbles of the
// same bytes.  Piece (c, h) is the 16 bytes h of pair c: values 16h to 16h + 15
// of sub-block 2c, then of 2c + 1.
template <>
inline Piece piece<Q4_K>(device const uchar* w, uint rb, uint t) {
	device const uint4* b = (device const uint4*)(w + (rb + (t >> 3)) * 144);
	const uint c = (t >> 1) & 3, h = t & 1;
	const uint4 head = b[0], q = b[1 + 2 * c + h];
	const float2 dm = float2(as_type<half2>(head.x));
	const float2 s0 = dm * scaleMin(2 * c, head.yzw), s1 = dm * scaleMin(2 * c + 1, head.yzw);
	const uint4 lo = q & 0x0f0f0f0f, hi = (q >> 4) & 0x0f0f0f0f;
	Piece p;
	#pragma unroll
	for (uint i = 0; i < 4; i++) {
		p.v[i] = float4(as_type<uchar4>(lo[i]));
		p.v[4 + i] = float4(as_type<uchar4>(hi[i]));
	}
	p.d = float4(s0.x, s0.x, s1.x, s1.x);
	p.m = float4(s0.y, s0.y, s1.y, s1.y);
	p.start = 256 * (t >> 3) + 64 * c + 16 * h + uint4(0, 8, 32, 40);
	return p;
}

// A Q6_K block is 210 bytes: 128 of low nibbles, 64 of high 2-bit pairs, 16
// int8 scales of 16 values each, and d.  Each half h of 128 values takes 64
// bytes of nibbles, 32 of pairs, and 8 scales: its value l + 32i (i < 4, l <
// 32) has the low or high nibble (i >= 2) of byte l + 32(i & 1), and bits 2i
// of the pairs' byte l.  Piece (h, g) is l from 8g to 8g + 7, for each i.  The
// values are stored plus 32.
template <>
inline Piece piece<Q6_K>(device const uchar* w, uint rb, uint t) {
	device const uchar* b = w + (rb + (t >> 3)) * 210;
	const uint h = (t >> 2) & 1, l0 = 8 * (t & 3);
	device const packed_uchar4* a = (device const packed_uchar4*)(b + 64 * h + l0);
	device const packed_uchar4* e = (device const packed_uchar4*)(b + 128 + 32 * h + l0);
	const uchar4 lo[4] = {uchar4(a[0]), uchar4(a[1]), uchar4(a[8]), uchar4(a[9])};
	const uchar4 hi[2] = {uchar4(e[0]), uchar4(e[1])};
	device const packed_char2* s = (device const packed_char2*)(b + 192 + 8 * h);
	const uint sc = l0 >> 4;
	Piece p;
	#pragma unroll
	for (uint i = 0; i < 4; i++) {
		p.v[i] = float4((lo[i] & 0xf) | (((hi[i & 1] >> (i & 2)) & 3) << 4));
		p.v[4 + i] = float4((lo[i] >> 4) | (((hi[i & 1] >> (4 + (i & 2))) & 3) << 4));
	}
	const float d = *(device const half*)(b + 208);
	p.d = d * float4(char2(s[0])[sc], char2(s[1])[sc], char2(s[2])[sc], char2(s[3])[sc]);
	p.m = 32 * p.d;
	p.start = 256 * (t >> 3) + 128 * h + l0 + uint4(0, 32, 64, 96);
	return p;
}

template <typename W, uint N>
inline void gemvPieceRun(device const float* x, device const uchar* w, device const float* bias, device float* y,
		constant Params& p, uint group, uint sg, uint simdLane) {
	const uint lane = simdLane % 8;
	const uint o = group * GEMV_QUANT_ROWS_PER_GROUP + 4 * sg + simdLane / 8;
	const uint B = N == 1 ? 1 : p.B;
	float acc[N] = {0};
	if (o < p.O) {
		for (uint t = lane; t < p.I / 32; t += 8) {
			const Piece v = piece<W>(w, o * (p.I / 256), t);
			for (uint b = 0; b < B; b++) {
				device const float* xb = x + b * p.I;
				float4 dots, sums;
				#pragma unroll
				for (uint r = 0; r < 4; r++) {
					device const float4* xs = (device const float4*)(xb + v.start[r]);
					const float4 xa = xs[0], xc = xs[1];
					dots[r] = dot(v.v[2 * r], xa) + dot(v.v[2 * r + 1], xc);
					sums[r] = dot(xa + xc, float4(1));
				}
				acc[b] += dot(v.d, dots) - dot(v.m, sums);
			}
		}
	}
	for (uint b = 0; b < B; b++) {
		// Add up each 8 lanes' parts, into the first of them.
		float s = acc[b];
		s += simd_shuffle_down(s, 4);
		s += simd_shuffle_down(s, 2);
		s += simd_shuffle_down(s, 1);
		if (lane == 0 && o < p.O) y[b * p.O + o] = s + bias[o];
	}
}

template <typename W>
kernel void gemvPiece(GEMV_ARGS) {
	const uint group = tg.x + tg.y * ntg.x;
	if (p.B == 1) {
		gemvPieceRun<W, 1>(x, w, bias, y, p, group, sg, lane);
	} else {
		gemvPieceRun<W, GEMV_MAX_ROWS>(x, w, bias, y, p, group, sg, lane);
	}
}

KERNEL("gemv_Q4_K", gemvPiece<Q4_K>)
KERNEL("gemv_Q6_K", gemvPiece<Q6_K>)
