// The products' fast path, on Metal 4's tensor ops: see tensorops.go.  Every
// variant computes
//
//	y[i, j] = scale * sum_k a[i, k] * b[k, j] + bias[j]
//
// with a (M, K), y (M, N), and b stored as (N, K) if TRANSB and (K, N) if not.
// The products are of bfloat16s (b may be float16), and the sums, bias and y
// float32.  Macros:
//
//	NAME    the kernel's name
//	TRANSB  b is stored as (N, K)
//	BIAS    there's a bias (and no scale or batches); otherwise there's a
//	        scale, and the matrices are stacked in batches
//	BT      b's element type: bfloat or half
//
// Each threadgroup of 4 SIMD-groups computes a TILE_M x TILE_N tile of y with
// matmul2d, which bounds-checks against the tensors' extents.

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

#ifdef BIAS
struct Params { uint M, K, N; };
#else
struct Params {
	uint M, K, N;
	float scale;
	// Elements between a's batches, before its first one, and between its
	// rows; then the same for y, whose rows are adjacent.
	uint aBatch, aStart, aStride;
	uint yBatch, yStart;
};
#endif

template <typename T>
using mat2d = tensor<device T, dextents<int32_t, 2>, tensor_inline>;

[[host_name(NAME)]] kernel void coop(device bfloat* a [[buffer(0)]], device BT* b [[buffer(1)]],
#ifdef BIAS
		device const float* bias [[buffer(2)]], device float* y [[buffer(3)]], constant Params& p [[buffer(4)]],
#else
		device float* y [[buffer(2)]], constant Params& p [[buffer(3)]],
#endif
		uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]]) {
	const int M = p.M, K = p.K, N = p.N;
#ifdef BIAS
	// See "Large grids" in products.metal.
	const uint ty = tg.y + tg.z * ntg.y;
	const uint aBase = 0, bBase = 0, yBase = 0, aStride = p.K;
#else
	const uint ty = tg.y;
	const uint aBase = p.aStart + tg.z * p.aBatch, bBase = tg.z * p.K * p.N, yBase = p.yStart + tg.z * p.yBatch;
	const uint aStride = p.aStride;
#endif
	const int i0 = ty * TILE_M, j0 = tg.x * TILE_N;
	if (i0 >= M) {
		return;
	}
	// Extents are innermost first: (columns, rows).
	mat2d<bfloat> A(a + aBase, dextents<int32_t, 2>(K, M), array<int32_t, 2>{1, int(aStride)});
#ifdef TRANSB
	mat2d<BT> B(b + bBase, dextents<int32_t, 2>(K, N));
	constexpr bool transB = true;
#else
	mat2d<BT> B(b + bBase, dextents<int32_t, 2>(N, K));
	constexpr bool transB = false;
#endif
	mat2d<float> Y(y + yBase, dextents<int32_t, 2>(N, M));
	constexpr auto desc = matmul2d_descriptor(TILE_M, TILE_N, static_cast<int>(dynamic_extent), false, transB, false);
	matmul2d<desc, execution_simdgroups<4>> op;
	auto mA = A.slice(0, i0);
#ifdef TRANSB
	auto mB = B.slice(0, j0);
#else
	auto mB = B.slice(j0, 0);
#endif
	auto mY = Y.slice(j0, i0);
	auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
	// run writes the product into acc (rather than adding it).
	op.run(mA, mB, acc);
	#pragma unroll
	for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
		if (acc.is_valid_element(e)) {
#ifdef BIAS
			const int j = j0 + acc.get_multidimensional_index(e)[0];
			acc[e] += j < N ? bias[j] : 0.0f;
#else
			acc[e] *= p.scale;
#endif
		}
	}
	acc.store(mY);
}
