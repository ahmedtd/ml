// Tiled matrix products.  Every kernel here computes a tile of
//
//	y[r, c] = sum_k A[r, k] B[c, k]
//
// in each threadgroup, walking k in steps of 16.  At each step the threads
// load A's and B's next elements into threadgroup memory, and then multiply
// them.  A and B are "virtual matrices": structs whose at(r, k) reads or
// computes an element, or gives 0 outside the matrix, and whose alongK says
// whether elements adjacent in k are adjacent in memory, or, if not, those
// adjacent in r are.  The loads are arranged so that adjacent threads read
// adjacent addresses.
//
// Large grids: there can be more rows of tiles than a dispatch may have
// threadgroups in a dimension, so tiledGrid may fold them over the grid's y
// and z.  Kernels compute their row of tiles with foldedRow, and must tolerate
// ones past the last (the fold can overshoot), as at does.

#define GRID uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]], \
	uint li [[thread_index_in_threadgroup]]

inline uint foldedRow(uint3 tg, uint3 ntg) { return tg.y + tg.z * ntg.y; }

// Rows is a matrix stored by rows: element (r, k) is at r*K + k.
template <typename W = F32>
struct Rows {
	device const uchar* w;
	uint R, K;
	Rows(device const void* w, uint R, uint K) : w((device const uchar*)w), R(R), K(K) {}
	bool alongK() const { return true; }
	float at(uint r, uint k) const { return r < R && k < K ? W::load(w, r * K + k) : 0; }
};

// Cols is a matrix stored by columns: element (r, k) is at k*R + r.
template <typename W = F32>
struct Cols {
	device const uchar* w;
	uint R, K;
	Cols(device const void* w, uint R, uint K) : w((device const uchar*)w), R(R), K(K) {}
	bool alongK() const { return false; }
	float at(uint r, uint k) const { return r < R && k < K ? W::load(w, k * R + r) : 0; }
};

// Either is Rows or Cols, as chosen at run time.
struct Either {
	device const float* w;
	uint R, K;
	bool rows;
	bool alongK() const { return rows; }
	float at(uint r, uint k) const { return r < R && k < K ? w[rows ? r * K + k : k * R + r] : 0; }
};

// SmallTile is a TILE x 16 tile of A or B.  Rows have an extra element, so
// that storing a column of it doesn't always use the same memory bank.
typedef float SmallTile[TILE][17];

template <typename M>
inline void loadSmall(threadgroup SmallTile& t, M m, uint r0, uint k0, uint lx, uint ly) {
	if (m.alongK()) {
		t[ly][lx] = m.at(r0 + ly, k0 + lx);
	} else {
		t[lx][ly] = m.at(r0 + lx, k0 + ly);
	}
}

// smallProduct is y[r0 + ly, c0 + lx], for thread (lx, ly) of 16 x 16, summed
// over k from k0 to k1.
template <typename MA, typename MB>
inline float smallProduct(MA a, MB b, uint r0, uint c0, uint k0, uint k1, uint lx, uint ly,
		threadgroup SmallTile& ta, threadgroup SmallTile& tb) {
	float acc = 0;
	for (uint k = k0; k < k1; k += 16) {
		loadSmall(ta, a, r0, k, lx, ly);
		loadSmall(tb, b, c0, k, lx, ly);
		barrier();
		for (uint i = 0; i < 16; i++) acc += ta[ly][i] * tb[lx][i];
		barrier();
	}
	return acc;
}

// SMALL_PRODUCT declares acc, and the element of y, (r, c), it's for.
#define SMALL_PRODUCT(a, b, tileR, tileC, k0, k1) \
	threadgroup SmallTile ta_, tb_; \
	const uint lx_ = li % 16, ly_ = li / 16; \
	const uint r = (tileR) * TILE + ly_, c = (tileC) * TILE + lx_; \
	const float acc = smallProduct(a, b, (tileR) * TILE, (tileC) * TILE, k0, k1, lx_, ly_, ta_, tb_);

// Big products have 16 x 16 threads that each compute a block of BLOCK x BLOCK
// elements of y, and so read 2*BLOCK elements of threadgroup memory for
// BLOCK*BLOCK multiply-adds, where the small ones read 2 for each.  On an M5
// Pro that's about 10 times as fast.
//
// A tile is BIG_TILE x 16, stored with k outer.  Thread (lx, ly) reads rows
// ly, ly + 16, ... of A's, and lx, lx + 16, ... of B's.  So that storing a row
// doesn't always use the same memory bank, row k of a tile holds element r at
// r ^ k, which only moves it within its group of 16.
typedef float BigTile[16 * BIG_TILE];

template <typename M>
inline void loadBig(threadgroup BigTile& t, M m, uint r0, uint k0, uint li) {
	if (m.alongK()) {
		const uint k = li % 16, r = li / 16;
		#pragma unroll
		for (uint n = 0; n < BLOCK; n++) t[k * BIG_TILE + 16 * n + (r ^ k)] = m.at(r0 + 16 * n + r, k0 + k);
	} else {
		const uint r = li % BIG_TILE;
		#pragma unroll
		for (uint n = 0; n < 16 * BIG_TILE / 256; n++) {
			const uint k = li / BIG_TILE + 256 / BIG_TILE * n;
			t[k * BIG_TILE + (r ^ k)] = m.at(r0 + r, k0 + k);
		}
	}
}

// Block is a thread's part of y: element (i, j) is of y's row r0 + ly + 16i
// and column c0 + lx + 16j.
struct Block {
	float4 v[BLOCK][BLOCK / 4];
	float at(uint i, uint j) const thread { return v[i][j / 4][j % 4]; }
};

template <typename MA, typename MB>
inline Block bigProduct(MA a, MB b, uint r0, uint c0, uint K, uint li, threadgroup BigTile& ta, threadgroup BigTile& tb) {
	const uint lx = li % 16, ly = li / 16;
	Block y;
	#pragma unroll
	for (uint i = 0; i < BLOCK; i++) {
		#pragma unroll
		for (uint j = 0; j < BLOCK / 4; j++) y.v[i][j] = 0;
	}
	for (uint k0 = 0; k0 < K; k0 += 16) {
		loadBig(ta, a, r0, k0, li);
		loadBig(tb, b, c0, k0, li);
		barrier();
		for (uint k = 0; k < 16; k++) {
			threadgroup const float* pa = ta + k * BIG_TILE + (ly ^ k);
			threadgroup const float* pb = tb + k * BIG_TILE + (lx ^ k);
			float4 vb[BLOCK / 4];
			#pragma unroll
			for (uint j = 0; j < BLOCK / 4; j++) {
				vb[j] = float4(pb[64 * j], pb[64 * j + 16], pb[64 * j + 32], pb[64 * j + 48]);
			}
			#pragma unroll
			for (uint i = 0; i < BLOCK; i++) {
				const float va = pa[16 * i];
				#pragma unroll
				for (uint j = 0; j < BLOCK / 4; j++) y.v[i][j] = fma(float4(va), vb[j], y.v[i][j]);
			}
		}
		barrier();
	}
	return y;
}

// BIG_PRODUCT declares acc, a Block, and EACH_BIG loops over the elements of y
// it holds that are inside y, (R, C): (r, c), and their values v.
#define BIG_PRODUCT(a, b, tileR, tileC, K) \
	threadgroup BigTile ta_, tb_; \
	const uint r0_ = (tileR) * BIG_TILE, c0_ = (tileC) * BIG_TILE; \
	const Block acc = bigProduct(a, b, r0_, c0_, K, li, ta_, tb_);
#define EACH_BIG(R, C, body) \
	_Pragma("unroll") \
	for (uint i_ = 0; i_ < BLOCK; i_++) { \
		const uint r = r0_ + li / 16 + 16 * i_; \
		if (r >= (R)) break; \
		_Pragma("unroll") \
		for (uint j_ = 0; j_ < BLOCK; j_++) { \
			const uint c = c0_ + li % 16 + 16 * j_; \
			if (c < (C)) { \
				const float v = acc.at(i_, j_); \
				body \
			} \
		} \
	}

// Dense layers.  x is (B, I), w (O, I), bias (O) and y (B, O).

struct DenseParams { uint B, I, O; };

// dense computes y = x wᵀ + bias.
template <typename W>
kernel void dense(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
		device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
		constant DenseParams& p [[buffer(4)]], GRID) {
	BIG_PRODUCT(Rows<>(x, p.B, p.I), Rows<W>(w, p.O, p.I), foldedRow(tg, ntg), tg.x, p.I)
	EACH_BIG(p.B, p.O, y[r * p.O + c] = v + bias[c];)
}

KERNEL("dense_big", dense<F32>)
KERNEL("dense_big_f16", dense<F16>)
KERNEL("dense_big_bf16", dense<BF16>)
KERNEL("dense_big_f8", dense<F8>)

// denseSmall is dense with small tiles, which Dense uses only for
// block-quantized w that it doesn't decode first.
template <typename W>
kernel void denseSmall(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
		device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
		constant DenseParams& p [[buffer(4)]], GRID) {
	SMALL_PRODUCT(Rows<>(x, p.B, p.I), Rows<W>(w, p.O, p.I), foldedRow(tg, ntg), tg.x, 0, p.I)
	if (r < p.B && c < p.O) y[r * p.O + c] = acc + bias[c];
}

KERNEL("dense_Q8_0", denseSmall<Q8_0>)
KERNEL("dense_Q4_K", denseSmall<Q4_K>)
KERNEL("dense_Q6_K", denseSmall<Q6_K>)
KERNEL("dense_F8B128", denseSmall<F8B128>)

// djdw computes djdw += djdyᵀ x.
[[host_name("djdw")]] kernel void djdw(device const float* x [[buffer(0)]], device const float* djdy [[buffer(1)]],
		device float* djdw [[buffer(2)]], constant DenseParams& p [[buffer(3)]], GRID) {
	SMALL_PRODUCT(Cols<>(djdy, p.O, p.B), Cols<>(x, p.I, p.B), foldedRow(tg, ntg), tg.x, 0, p.B)
	if (r < p.O && c < p.I) djdw[r * p.I + c] += acc;
}

// djdx computes djdx += djdy w.
template <typename W>
kernel void djdx(device const float* djdy [[buffer(0)]], device const uchar* w [[buffer(1)]],
		device float* djdx [[buffer(2)]], constant DenseParams& p [[buffer(3)]], GRID) {
	SMALL_PRODUCT(Rows<>(djdy, p.B, p.O), Cols<W>(w, p.I, p.O), foldedRow(tg, ntg), tg.x, 0, p.O)
	if (r < p.B && c < p.I) djdx[r * p.I + c] += acc;
}

KERNEL("djdx", djdx<F32>)
KERNEL("djdx_f16", djdx<F16>)
KERNEL("djdx_bf16", djdx<BF16>)
KERNEL("djdx_f8", djdx<F8>)
KERNEL("djdx_Q8_0", djdx<Q8_0>)
KERNEL("djdx_Q4_K", djdx<Q4_K>)
KERNEL("djdx_Q6_K", djdx<Q6_K>)
KERNEL("djdx_F8B128", djdx<F8B128>)

// Batched products, y = scale * a b, of a (M, K) and b (K, N), either of which
// may be stored transposed.  See package matmul.

struct MatMulParams {
	uint M, K, N;
	// Bit 0: a is transposed; 1: b is; 2: add to y.
	uint flags;
	float scale;
	// Elements between a's batches, and before its first one; then the same
	// for y.
	uint aBatch, aStart, yBatch, yStart;
};

inline Either matmulA(device const float* a, constant MatMulParams& p, uint batch) {
	return {a + p.aStart + batch * p.aBatch, p.M, p.K, (p.flags & 1) == 0};
}

inline Either matmulB(device const float* b, constant MatMulParams& p, uint batch) {
	return {b + batch * p.K * p.N, p.N, p.K, (p.flags & 2) != 0};
}

inline void matmulStore(device float* y, constant MatMulParams& p, uint batch, uint r, uint c, float v) {
	device float& out = y[p.yStart + batch * p.yBatch + r * p.N + c];
	out = p.flags & 4 ? out + p.scale * v : p.scale * v;
}

[[host_name("matmul")]] kernel void matmul(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
		device float* y [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], GRID) {
	BIG_PRODUCT(matmulA(a, p, tg.z), matmulB(b, p, tg.z), tg.y, tg.x, p.K)
	EACH_BIG(p.M, p.N, matmulStore(y, p, tg.z, r, c, v);)
}

// matmul_small is for products with too few big tiles to keep the GPU busy:
// see matmulKernel.
[[host_name("matmul_small")]] kernel void matmulSmall(device const float* a [[buffer(0)]],
		device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
		constant MatMulParams& p [[buffer(3)]], GRID) {
	SMALL_PRODUCT(matmulA(a, p, tg.z), matmulB(b, p, tg.z), tg.y, tg.x, 0, p.K)
	if (r < p.M && c < p.N) matmulStore(y, p, tg.z, r, c, acc);
}

// The rows kernels are for products with at most MATMUL_ROWS_MAX rows of a, as
// in a language model's attention when it generates a token at a time.  They're
// limited by reading b, the keys or values in the cache, which the tiled
// kernels do at about a tenth of the rate that memory allows.  These read it
// in order, in vectors, and don't copy it to threadgroup memory.

// matmul_rows_transb is for a transposed b.  Each thread computes a column.
[[host_name("matmul_rows_transb")]] kernel void matmulRowsTransB(device const float* a [[buffer(0)]],
		device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
		constant MatMulParams& p [[buffer(3)]],
		uint3 tg [[threadgroup_position_in_grid]], uint li [[thread_index_in_threadgroup]]) {
	const uint j = tg.x * MATMUL_ROWS_TRANSB_COLS + li;
	if (j >= p.N) return;
	device const float* A = a + p.aStart + tg.z * p.aBatch;
	device const float* B = b + (tg.z * p.N + j) * p.K;
	float acc[MATMUL_ROWS_MAX] = {0};
	const uint K4 = p.K & ~3u;
	for (uint k = 0; k < K4; k += 4) {
		const float4 v = float4(*(device const packed_float4*)(B + k));
		for (uint i = 0; i < p.M; i++) acc[i] += dot(float4(*(device const packed_float4*)(A + i * p.K + k)), v);
	}
	for (uint k = K4; k < p.K; k++) {
		for (uint i = 0; i < p.M; i++) acc[i] += A[i * p.K + k] * B[k];
	}
	for (uint i = 0; i < p.M; i++) y[p.yStart + tg.z * p.yBatch + i * p.N + j] = p.scale * acc[i];
}

// matmul_rows is for b as it is.  Each SIMD-group computes 4 columns, its
// threads sharing b's rows.
[[host_name("matmul_rows")]] kernel void matmulRows(device const float* a [[buffer(0)]],
		device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
		constant MatMulParams& p [[buffer(3)]],
		uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
		uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
	const uint j = tg.x * MATMUL_ROWS_COLS + sg * 4;
	if (j >= p.N) return;
	const uint cols = min(p.N - j, 4u);
	device const float* A = a + p.aStart + tg.z * p.aBatch;
	device const float* B = b + tg.z * p.K * p.N + j;
	float4 acc[MATMUL_ROWS_MAX] = {float4(0)};
	if (cols == 4) {
		for (uint k = lane; k < p.K; k += lanes) {
			const float4 v = float4(*(device const packed_float4*)(B + k * p.N));
			for (uint i = 0; i < p.M; i++) acc[i] += A[i * p.K + k] * v;
		}
	} else {
		for (uint k = lane; k < p.K; k += lanes) {
			for (uint c = 0; c < cols; c++) {
				for (uint i = 0; i < p.M; i++) acc[i][c] += A[i * p.K + k] * B[k * p.N + c];
			}
		}
	}
	for (uint i = 0; i < p.M; i++) {
		const float4 s = p.scale * simd_sum(acc[i]);
		if (lane == 0) {
			for (uint c = 0; c < cols; c++) y[p.yStart + tg.z * p.yBatch + i * p.N + j + c] = s[c];
		}
	}
}

// The blocks kernels are for products with 8 or 16 rows of a, and N and K that
// are multiples of 8: too many rows for the rows kernels, and too few for the
// big tiles, most of whose rows would be empty.  (Gemma 4's global layers have
// 16 for each token.)  They use Metal's 8 x 8 matrices, loaded straight from
// the operands.  Each SIMD-group computes MATMUL_BLOCKS_COLS columns of y.

#define MATMUL_BLOCKS (MATMUL_BLOCKS_COLS / 8)

// RowBlocks is 2 blocks of 8 rows of y, for MATMUL_BLOCKS_COLS columns.
struct RowBlocks { simdgroup_float8x8 m[2][MATMUL_BLOCKS]; };

// blocksRun sums over k from k0, in steps of kStep, for columns from j0.  b is
// stored as (N, K) if TransB and (K, N) if not.
template <bool TransB>
inline void blocksRun(thread RowBlocks& acc, device const float* A, device const float* B, constant MatMulParams& p,
		uint rows, uint cols, uint j0, uint k0, uint kStep) {
	#pragma unroll
	for (uint i = 0; i < 2; i++) {
		#pragma unroll
		for (uint j = 0; j < MATMUL_BLOCKS; j++) acc.m[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
	}
	for (uint k = k0; k < p.K; k += kStep) {
		simdgroup_float8x8 a[2];
		#pragma unroll
		for (uint i = 0; i < 2; i++) {
			if (i < rows) simdgroup_load(a[i], A + 8 * i * p.K + k, p.K);
		}
		#pragma unroll
		for (uint j = 0; j < MATMUL_BLOCKS; j++) {
			if (j >= cols) continue;
			simdgroup_float8x8 b;
			if (TransB) {
				simdgroup_load(b, B + (j0 + 8 * j) * p.K + k, p.K, ulong2(0, 0), true);
			} else {
				simdgroup_load(b, B + k * p.N + j0 + 8 * j, p.N);
			}
			#pragma unroll
			for (uint i = 0; i < 2; i++) {
				if (i < rows) simdgroup_multiply_accumulate(acc.m[i][j], a[i], b, acc.m[i][j]);
			}
		}
	}
}

// matmul_blocks_transb is for a transposed b, where K is small: each SIMD-group
// computes its own columns.
[[host_name("matmul_blocks_transb")]] kernel void matmulBlocksTransB(device const float* a [[buffer(0)]],
		device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
		constant MatMulParams& p [[buffer(3)]],
		uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
		uint sgs [[simdgroups_per_threadgroup]]) {
	const uint j0 = (tg.x * sgs + sg) * MATMUL_BLOCKS_COLS;
	if (j0 >= p.N) return;
	const uint rows = p.M / 8, cols = min((p.N - j0) / 8, uint(MATMUL_BLOCKS));
	RowBlocks acc;
	blocksRun<true>(acc, a + p.aStart + tg.z * p.aBatch, b + tg.z * p.N * p.K, p, rows, cols, j0, 0, 8);
	device float* Y = y + p.yStart + tg.z * p.yBatch + j0;
	const simdgroup_float8x8 scale(p.scale); // along the diagonal
	for (uint i = 0; i < rows; i++) {
		for (uint j = 0; j < cols; j++) simdgroup_store(acc.m[i][j] * scale, Y + 8 * i * p.N + 8 * j, p.N);
	}
}

// matmul_blocks is for b as it is, where K is large and N small: the
// threadgroup's SIMD-groups all compute the same columns, each for some of k,
// and then add up their parts.
[[host_name("matmul_blocks")]] kernel void matmulBlocks(device const float* a [[buffer(0)]],
		device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
		constant MatMulParams& p [[buffer(3)]],
		uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
		uint sgs [[simdgroups_per_threadgroup]], uint li [[thread_index_in_threadgroup]]) {
	// parts[s] is SIMD-group s's part, by rows.
	threadgroup float parts[8][16 * MATMUL_BLOCKS_COLS];
	const uint j0 = tg.x * MATMUL_BLOCKS_COLS;
	const uint rows = p.M / 8, cols = min((p.N - j0) / 8, uint(MATMUL_BLOCKS));
	RowBlocks acc;
	blocksRun<false>(acc, a + p.aStart + tg.z * p.aBatch, b + tg.z * p.N * p.K, p, rows, cols, j0, 8 * sg, 8 * sgs);
	for (uint i = 0; i < rows; i++) {
		for (uint j = 0; j < cols; j++) {
			simdgroup_store(acc.m[i][j], parts[sg] + 8 * i * MATMUL_BLOCKS_COLS + 8 * j, MATMUL_BLOCKS_COLS);
		}
	}
	barrier();
	device float* Y = y + p.yStart + tg.z * p.yBatch + j0;
	for (uint e = li; e < 8 * rows * MATMUL_BLOCKS_COLS; e += 256) {
		const uint i = e / MATMUL_BLOCKS_COLS, j = e % MATMUL_BLOCKS_COLS;
		if (j >= 8 * cols) continue;
		float s = 0;
		for (uint g = 0; g < sgs; g++) s += parts[g][e];
		Y[i * p.N + j] = p.scale * s;
	}
}

// Convolutions, as "implicit GEMM": products with a virtual matrix whose
// elements are computed from the tensor as the tiles are loaded, so nothing
// larger than the tensors is allocated.
//
// With M = N*OH*OW output pixels and K = KH*KW*Cin taps per patch, it's the
// classic im2col matrix, (M, K), with a patch per row:
//
//	patch(m, k) = x[n, oh*sH - pH + kh, ow*sW - pW + kw, ci]
//	    where m = (n, oh, ow) and k = (kh, kw, ci) in row-major order,
//	    and pixels outside x are 0.
//
// Then the convolution is y (M, Cout) = patch wᵀ + bias, as a dense layer is,
// and djdw (Cout, K) = djdyᵀ patch.
//
// djdx is computed as a gather rather than the usual col2im scatter, whose
// writes would conflict.  With P = N*H*W input pixels and R = KH*KW*Cout:
//
//	djdx (P, Cin) = gathered (P, R) * wr (R, Cin)
//	gathered(p, r) = djdy[n, oh, ow, co]
//	    where p = (n, ih, iw), r = (kh, kw, co), and oh = (ih + pH - kh) / sH
//	    (ow likewise), or 0 if that division isn't exact or lands outside
//	    the output.
//	wr(r, ci) = w[co, kh, kw, ci]

// Keep in sync with convParams.
struct ConvParams {
	uint N, H, W, Cin;
	uint OH, OW, KH, KW;
	uint Cout, sH, sW, pH;
	uint pW, M, K, P;
	uint R, splitRows;
};

inline float patch(device const float* x, constant ConvParams& p, uint m, uint k) {
	if (m >= p.M || k >= p.K) return 0;
	const uint ow = m % p.OW, oh = m / p.OW % p.OH, n = m / p.OW / p.OH;
	const uint ci = k % p.Cin, kw = k / p.Cin % p.KW, kh = k / p.Cin / p.KW;
	const int ih = int(oh * p.sH + kh) - int(p.pH), iw = int(ow * p.sW + kw) - int(p.pW);
	if (ih < 0 || iw < 0 || ih >= int(p.H) || iw >= int(p.W)) return 0;
	return x[((n * p.H + uint(ih)) * p.W + uint(iw)) * p.Cin + ci];
}

// Patches is patch, and PatchesT its transpose, for k (patch's m) up to end.
struct Patches {
	device const float* x;
	constant ConvParams& p;
	bool alongK() const { return true; }
	float at(uint r, uint k) const { return patch(x, p, r, k); }
};

struct PatchesT {
	device const float* x;
	constant ConvParams& p;
	uint end;
	bool alongK() const { return false; }
	float at(uint r, uint k) const { return k < end ? patch(x, p, k, r) : 0; }
};

[[host_name("conv2d")]] kernel void conv2d(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
		device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
		constant ConvParams& p [[buffer(4)]], GRID) {
	const Patches a{x, p};
	SMALL_PRODUCT(a, Rows<>(w, p.Cout, p.K), foldedRow(tg, ntg), tg.x, 0, p.K)
	if (r < p.M && c < p.Cout) y[r * p.Cout + c] = acc + bias[c];
}

// conv2d_djdw computes djdw in split partial sums.  The sum over output pixels
// is long, while djdw is small, so a threadgroup for each tile of it would
// leave the GPU nearly idle.  Instead, each sums one split of splitRows pixels
// (a multiple of 16) for one tile:
//
//	partial[s, o, k] = sum over m in split s of djdy[m, o] * patch(m, k)
//
// The splits are along the grid's x, and col_sum_accumulate then adds their
// sums into djdw.
[[host_name("conv2d_djdw")]] kernel void conv2dDjdw(device const float* x [[buffer(0)]],
		device const float* djdy [[buffer(1)]], device float* partial [[buffer(2)]],
		constant ConvParams& p [[buffer(3)]], GRID) {
	const uint tilesX = (p.K + TILE - 1) / TILE;
	const uint s = tg.x / tilesX;
	const uint begin = s * p.splitRows, end = min(p.M, begin + p.splitRows);
	const PatchesT b{x, p, end};
	SMALL_PRODUCT(Cols<>(djdy, p.Cout, end), b, foldedRow(tg, ntg), tg.x % tilesX, begin, end)
	if (r < p.Cout && c < p.K) partial[(s * p.Cout + r) * p.K + c] = acc;
}

struct Gathered {
	device const float* djdy;
	constant ConvParams& p;
	bool alongK() const { return true; }
	float at(uint px, uint r) const {
		if (px >= p.P || r >= p.R) return 0;
		const uint iw = px % p.W, ih = px / p.W % p.H, n = px / p.W / p.H;
		const uint co = r % p.Cout, kw = r / p.Cout % p.KW, kh = r / p.Cout / p.KW;
		const int th = int(ih + p.pH) - int(kh), tw = int(iw + p.pW) - int(kw);
		if (th < 0 || tw < 0) return 0;
		const uint uh = th, uw = tw;
		if (uh % p.sH != 0 || uw % p.sW != 0) return 0;
		const uint oh = uh / p.sH, ow = uw / p.sW;
		if (oh >= p.OH || ow >= p.OW) return 0;
		return djdy[((n * p.OH + oh) * p.OW + ow) * p.Cout + co];
	}
};

struct ConvWeightsT {
	device const float* w;
	constant ConvParams& p;
	bool alongK() const { return false; }
	float at(uint ci, uint r) const {
		if (r >= p.R || ci >= p.Cin) return 0;
		const uint co = r % p.Cout, kw = r / p.Cout % p.KW, kh = r / p.Cout / p.KW;
		return w[((co * p.KH + kh) * p.KW + kw) * p.Cin + ci];
	}
};

// TODO: with stride s > 1, all but 1/s^2 of what's gathered is zeros.
// Splitting the input pixels by their phase, and dispatching each phase with
// only the taps that can reach it, would skip them.
[[host_name("conv2d_djdx")]] kernel void conv2dDjdx(device const float* djdy [[buffer(0)]],
		device const float* w [[buffer(1)]], device float* djdx [[buffer(2)]],
		constant ConvParams& p [[buffer(3)]], GRID) {
	const Gathered a{djdy, p};
	const ConvWeightsT b{w, p};
	SMALL_PRODUCT(a, b, foldedRow(tg, ntg), tg.x, 0, p.R)
	if (r < p.P && c < p.Cin) djdx[r * p.Cin + c] += acc;
}

// Partial sums of the columns of X, (M, N), over the rows of each split:
//
//	partial[s, c] = sum over rows r in split s of X[r, c]
//
// where split s is rows s*splitRows to (s+1)*splitRows.  col_sum_accumulate
// alone has a thread per column, which leaves the GPU idle if there are few
// columns and many rows; these spread the rows over threadgroups too, and it
// then adds up the splits.  Threadgroup (x, s) sums 16 columns, with 16
// threads for each.

struct PartialParams { uint M, N, splitRows; };

template <typename F>
inline void colSumPartial(F f, device float* partial, constant PartialParams& p, uint2 tg, uint li,
		threadgroup SmallTile& sums) {
	const uint lx = li % 16, ly = li / 16, c = tg.x * 16 + lx, s = tg.y;
	const uint end = min(p.M, (s + 1) * p.splitRows);
	float acc = 0;
	if (c < p.N) {
		for (uint r = s * p.splitRows + ly; r < end; r += 16) acc += f.at(r * p.N + c);
	}
	sums[ly][lx] = acc;
	barrier();
	if (ly == 0 && c < p.N) {
		float total = 0;
		for (uint i = 0; i < 16; i++) total += sums[i][lx];
		partial[s * p.N + c] = total;
	}
}

struct Element {
	device const float* x;
	float at(uint i) const { return x[i]; }
};

struct ElementProduct {
	device const float* x;
	device const float* y;
	float at(uint i) const { return x[i] * y[i]; }
};

[[host_name("col_sum_partial")]] kernel void colSumPartialKernel(device const float* X [[buffer(0)]],
		device float* partial [[buffer(1)]], constant PartialParams& p [[buffer(2)]],
		uint2 tg [[threadgroup_position_in_grid]], uint li [[thread_index_in_threadgroup]]) {
	threadgroup SmallTile sums;
	colSumPartial(Element{X}, partial, p, tg, li, sums);
}

[[host_name("col_sum_product_partial")]] kernel void colSumProductPartialKernel(device const float* X [[buffer(0)]],
		device const float* Y [[buffer(1)]], device float* partial [[buffer(2)]],
		constant PartialParams& p [[buffer(3)]],
		uint2 tg [[threadgroup_position_in_grid]], uint li [[thread_index_in_threadgroup]]) {
	threadgroup SmallTile sums;
	colSumPartial(ElementProduct{X, Y}, partial, p, tg, li, sums);
}
