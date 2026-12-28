//go:build darwin && arm64

package mtlops

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/mtlops/mtl"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// The products' fast path: Metal 4 tensor ops (MetalPerformancePrimitives'
// matmul2d), which on M5 run on the neural accelerators in the GPU cores.
// The host code follows vkops's cooperative matrix kernels', whose bindings
// and params the kernels here share, and whose names ("coop") it keeps.
//
// The kernels multiply bfloat16s, so operands in other formats are
// converted first, by WGSL kernels (wgpuops.Kernels' Coop ones), into a
// scratch buffer per operand; or, for the dense kernels' w, as they're
// loaded, by the kernel.

// coopTileM and coopTileN are the rows and columns of the output tile
// computed by each threadgroup of the tensor-op kernels.  Variables, so
// that BenchmarkCoopTiles can try others; they take effect in
// NewAccelerator.
var (
	coopTileM = 64
	coopTileN = 128
)

// denseFormats are the formats of w that the dense kernels read directly,
// and denseNames their kernels.  matmul2d multiplies bfloat16 by float16
// itself; other formats are converted to bfloat16 first.
var (
	denseFormats = [...]tensor.DType{tensor.BF16, tensor.F16}
	denseNames   = [...]string{"dense", "dense-f16"}
)

// denseFusedMaxRows is, for each of denseFormats, the most rows of x for
// which the dense kernel reads w in its own format, rather than converted
// first.  matmul2d does that at no cost.  A variable, so that tests can try
// both ways.
var denseFusedMaxRows = [...]int{math.MaxInt, math.MaxInt}

// coopSrc is the tensor-op kernels' MSL.  Every variant computes
//
//	y[i, j] = scale * sum_k a[i, k] * b[k, j] + bias[j]
//
// with a (M, K), y (M, N), and b stored as (N, K) if TRANSB and (K, N) if
// not, as vkops's cooperative matrix kernels do, with the same bindings and
// params.  The products are of bfloat16s (b may be float16), and the sums,
// bias and y float32.  Macros:
//
//	TRANSB  b is stored as (N, K)
//	BIAS    there's a bias (and no scale or batches); otherwise there's a
//	        scale, and the matrices are stacked in batches
//	BT      b's element type: bfloat or half
//
// Each threadgroup of 4 SIMD-groups computes a TILE_M x TILE_N tile of y with
// matmul2d, which bounds-checks against the tensors' extents.
const coopSrc = `
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifdef BIAS
struct Params { uint M, K, N, pad; };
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

kernel void coop(device bfloat* a [[buffer(0)]], device BT* b [[buffer(1)]],
#ifdef BIAS
		device const float* bias [[buffer(2)]], device float* y [[buffer(3)]], constant Params& p [[buffer(4)]],
#else
		device float* y [[buffer(2)]], constant Params& p [[buffer(3)]],
#endif
		uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]]) {
	const int M = p.M, K = p.K, N = p.N;
#ifdef BIAS
	// See "Large grids" in wgpuops's shaders.go.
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
`

// coopSources returns the tensor-op kernels.
func coopSources(dev *device) []source {
	_ = dev
	ro, rw, uni := wgpuops.ReadOnly, wgpuops.ReadWrite, wgpuops.Uniform
	variant := func(name string, bindings []wgpuops.Binding, macros ...string) source {
		var b strings.Builder
		fmt.Fprintf(&b, "#define TILE_M %d\n#define TILE_N %d\n", coopTileM, coopTileN)
		for _, m := range macros {
			fmt.Fprintf(&b, "#define %s\n", m)
		}
		return source{
			Kernel:      wgpuops.Kernel{Label: "coop-" + name, Coop: true, Bindings: bindings},
			MSL:         b.String() + coopSrc,
			Entry:       "coop",
			Threads:     mtl.Size{Width: 128, Height: 1, Depth: 1},
			LangVersion: mtl.LanguageVersion4_0,
		}
	}
	matmul := []wgpuops.Binding{ro, ro, rw, uni}
	dense := []wgpuops.Binding{ro, ro, ro, rw, uni}
	return []source{
		variant("matmul", matmul, "BT bfloat"),
		variant("matmul-transb", matmul, "BT bfloat", "TRANSB"),
		variant("dense", dense, "BT bfloat", "TRANSB", "BIAS"),
		variant("dense-f16", dense, "BT half", "TRANSB", "BIAS"),
	}
}

// coopMinRows is the fewest rows of output for which the cooperative matrix
// kernels are used.  A threadgroup computes coopTileM rows even if there
// are fewer, so for very few rows the WGSL kernels do less work.
const coopMinRows = 16

// coopKernels are the tensor-op kernels, and those that convert
// their operands.  They're nil if the device doesn't support them.
type coopKernels struct {
	matmul, matmulTransB *kernel

	// dense[f] reads w in format denseFormats[f].
	dense [len(denseFormats)]*kernel

	// softmax is the softmax of float32s, rounded to bfloat16.
	softmax *kernel

	// toBF16 convert from each format but BF16.
	toBF16 weightKernels

	// operands hold the converted operands of the last product, or of the
	// last attention (q, k and v), and grow as needed.
	operands [3]*buffer
}

// SetBF16 sets whether Dense, MatMul and Attention may round their operands
// to bfloat16, as PyTorch's autocast does, where the device has Metal 4
// tensor ops (see DeviceInfo).  The sums, and results, are still float32.  It's
// off at first.  Gradient operations, and products that are transposed or
// accumulated as gradients are, always use float32.
//
// While it's on, the accelerator keeps bfloat16 copies of the latest
// product's operands; turning it off frees them, and Attention's working
// memory.
//
// It reports whether the setting has any effect: if the device doesn't have
// the hardware, everything stays float32.
func (acc *Accelerator) SetBF16(on bool) bool {
	acc.bf16 = on && acc.coop.matmul != nil
	if !acc.bf16 {
		for _, b := range acc.grown() {
			acc.freeGrown(b)
		}
	}
	return acc.coop.matmul != nil
}

// BF16 reports whether SetBF16 is on.
func (acc *Accelerator) BF16() bool { return acc.bf16 }

// useCoop reports whether a product with the given number of output rows
// should use the tensor-op kernels.
func (acc *Accelerator) useCoop(rows int) bool {
	return acc.bf16 && rows >= coopMinRows
}

// bf16Operand returns a buffer with t's elements in bfloat16: t's own, or
// operand buffer i, after recording the conversion into it.
func (acc *Accelerator) bf16Operand(i int, name string, t tensor.Tensor) (*buffer, error) {
	if t.DType() == tensor.BF16 {
		return acc.anyBuffer(name, t)
	}
	src, k, err := acc.weightBuffer(name, t, acc.coop.toBF16)
	if err != nil {
		return nil, err
	}
	size := tensor.Size(t.Shape())
	words := f16Words(size)
	dst, err := acc.grow(&acc.coop.operands[i], "bf16 operand", words)
	if err != nil {
		return nil, err
	}
	return dst, acc.run(k, elementwiseGrid(words), []*buffer{src, dst}, []uint32{uint32(words), uint32(size)}, false)
}

// bf16Operands is bf16Operand for both operands.
func (acc *Accelerator) bf16Operands(aName string, a tensor.Tensor, bName string, b tensor.Tensor) ([]*buffer, error) {
	ab, err := acc.bf16Operand(0, aName, a)
	if err != nil {
		return nil, err
	}
	bb, err := acc.bf16Operand(1, bName, b)
	if err != nil {
		return nil, err
	}
	return []*buffer{ab, bb}, nil
}

// denseCoop is Dense on the tensor-op kernels.
func (acc *Accelerator) denseCoop(w, x tensor.Tensor, b, y *buffer, batchSize, inputSize, outputSize int) error {
	if batchSize*outputSize == 0 {
		return nil
	}
	// x is converted first: it's read once for each tile of y's columns, so
	// converting it as it's loaded is slower.
	xb, err := acc.bf16Operand(0, "x", x)
	if err != nil {
		return err
	}
	f := slices.Index(denseFormats[:], w.DType())
	var wb *buffer
	if f >= 0 && batchSize <= denseFusedMaxRows[f] {
		wb, err = acc.anyBuffer("w", w)
	} else {
		f = 0
		wb, err = acc.bf16Operand(1, "w", w)
	}
	if err != nil {
		return err
	}
	bufs := []*buffer{xb, wb}
	return acc.runTiled(acc.coop.dense[f], batchSize*outputSize,
		ceilDiv(outputSize, coopTileN), ceilDiv(batchSize, coopTileM), append(bufs, b, y),
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// matMulCoop is MatMul on the tensor-op kernels.
func (acc *Accelerator) matMulCoop(a, b tensor.Tensor, y *buffer, g matmul.Geometry) error {
	k := acc.coop.matmul
	if g.TransB {
		k = acc.coop.matmulTransB
	}
	wgX, wgY := ceilDiv(g.N, coopTileN), ceilDiv(g.M, coopTileM)
	if err := acc.checkTiles(k.label, wgX, wgY, g.Batch); err != nil {
		return err
	}
	bufs, err := acc.bf16Operands("a", a, "b", b)
	if err != nil {
		return err
	}
	return acc.run(k, grid{uint32(wgX), uint32(wgY), uint32(g.Batch)}, append(bufs, y),
		[]uint32{uint32(g.M), uint32(g.K), uint32(g.N), math.Float32bits(g.EffectiveScale()),
			uint32(g.M * g.K), 0, uint32(g.K), uint32(g.M * g.N), 0}, false)
}
