package wgpuops

import (
	"embed"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// Cooperative matrices are GPU hardware for multiplying small matrices, such
// as NVIDIA's tensor cores.  On an RTX 5080 they multiply large matrices
// over 10 times as fast as the WGSL kernels, but only in 16-bit precision.
//
// gogpu/naga can't compile cooperative matrices from WGSL, so these kernels
// are GLSL compiled to SPIR-V ahead of time, which wgpu passes to Vulkan as
// it is.  That also needs a wgpu that enables Vulkan's cooperative matrix
// extension, and says so through CooperativeMatrixProperties.  (No release
// of gogpu/wgpu does yet.)  Without it, the WGSL kernels are used.
//
// The kernels only read bfloat16, so operands in other formats are converted
// first, by WGSL kernels, into a scratch buffer per operand.  (NVIDIA's driver
// would let the kernels convert blocks as they load them, but the hardware's
// reported configurations don't allow for that, so it isn't valid Vulkan.  It
// isn't faster either.)

//go:generate python3 spirv/compile.py

//go:embed spirv
var spirvFS embed.FS

// coopTileSize is the edge length of the output tile computed by each
// workgroup of the cooperative matrix kernels.
const coopTileSize = 128

// coopMinRows is the fewest rows of output for which the cooperative matrix
// kernels are used.  A workgroup computes 128 rows even if there are fewer,
// so for very few rows the WGSL kernels do less work.
const coopMinRows = 16

// coopKernels are the cooperative matrix kernels, and those that convert
// their operands.  They're nil if the device doesn't support them.
type coopKernels struct {
	dense, matmul, matmulTransB *kernel

	// softmax is the softmax of float32s, rounded to bfloat16.
	softmax *kernel

	// toBF16 convert from each format but BF16.
	toBF16 weightKernels

	// operands hold the converted operands of the last product, or of the
	// last attention (q, k and v), and grow as needed.
	operands [3]*buffer
}

func (c *coopKernels) all() []*kernel {
	return []*kernel{c.dense, c.matmul, c.matmulTransB, c.softmax, c.toBF16.f32, c.toBF16.f16, c.toBF16.f8}
}

// toBF16WGSL rounds w to bfloat16 (to nearest even), packed as a BF16 tensor
// is.  Element i of y holds elements 2i and 2i+1 of w.
var toBF16WGSL = bf16WGSL + elementwiseWGSL(
	[]string{"read> w: array<f32>", "read_write> y: array<u32>"},
	"    size: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
	`        let j = 2u * i;
        var hi = 0u;
        if (j + 1u < params.size) {
            hi = bf16(w[j + 1u]);
        }
        y[i] = bf16(w[j]) | (hi << 16u);`)

// bf16WGSL defines bf16, which rounds to bfloat16, to nearest even.
const bf16WGSL = `
fn bf16(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    // Rounding could carry a NaN's bits out of its exponent.
    return select((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u, 0x7fc0u, (u & 0x7fffffffu) > 0x7f800000u);
}
`

// coopFeatures are the features that the cooperative matrix kernels' SPIR-V
// capabilities need.
const coopFeatures = gputypes.Features(gputypes.FeatureShaderF16 | gputypes.FeatureSubgroupOperations | gputypes.FeatureSubgroupBarrier)

// coopSupported reports whether adapter can run the cooperative matrix
// kernels.
func coopSupported(adapter *wgpu.Adapter) bool {
	// The kernels' workgroups are 4 subgroups of 32 invocations, the only size
	// NVIDIA has.  Other vendors' sizes vary, and are untested.
	const nvidia = 0x10de
	if adapter.Info().VendorID != nvidia || !adapter.Features().ContainsAll(coopFeatures) {
		return false
	}
	a, ok := any(adapter).(interface {
		CooperativeMatrixProperties() []struct {
			M, N, K    uint32
			AB, Result string
		}
	})
	if !ok {
		return false
	}
	for _, p := range a.CooperativeMatrixProperties() {
		if p.M == 16 && p.N == 16 && p.K == 16 && p.AB == "bf16" && p.Result == "f32" {
			return true
		}
	}
	return false
}

// newCoopKernels compiles the cooperative matrix kernels.
func (acc *Accelerator) newCoopKernels() error {
	ro := gputypes.BufferBindingTypeReadOnlyStorage
	rw := gputypes.BufferBindingTypeStorage
	uni := gputypes.BufferBindingTypeUniform
	for _, k := range []struct {
		dst      **kernel
		file     string
		bindings []gputypes.BufferBindingType
	}{
		{&acc.coop.dense, "dense", []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.coop.matmul, "matmul", []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.coop.matmulTransB, "matmul-transb", []gputypes.BufferBindingType{ro, ro, rw, uni}},
	} {
		b, err := spirvFS.ReadFile("spirv/" + k.file + ".spv")
		if err != nil {
			return err
		}
		words := make([]uint32, len(b)/4)
		for i := range words {
			words[i] = binary.LittleEndian.Uint32(b[4*i:])
		}
		label := "coop-" + k.file
		*k.dst, err = newKernel(acc.device, &wgpu.ShaderModuleDescriptor{Label: label, SPIRV: words}, k.bindings...)
		if err != nil {
			return err
		}
	}
	reads := []string{"j", "j + 1u"}
	for _, k := range []struct {
		dst         **kernel
		label, wgsl string
	}{
		{&acc.coop.toBF16.f32, "f32-to-bf16", toBF16WGSL},
		{&acc.coop.toBF16.f16, "f16-to-bf16", w16Variant(toBF16WGSL, loadF16WGSL, reads...)},
		{&acc.coop.toBF16.f8, "f8-to-bf16", w16Variant(toBF16WGSL, loadF8E4M3WGSL, reads...)},
		{&acc.coop.softmax, "softmax-bf16", softmaxBF16WGSL},
	} {
		var err error
		*k.dst, err = newKernel(acc.device, &wgpu.ShaderModuleDescriptor{Label: k.label, WGSL: k.wgsl}, ro, rw, uni)
		if err != nil {
			return err
		}
	}
	// The block-quantized formats' are the accelerator's, which it has
	// whether or not it has cooperative matrices.
	acc.coop.toBF16.quant = acc.toBF16Q
	return nil
}

// bf16Operand returns a buffer with t's elements in bfloat16: t's own, or
// operand buffer i, after recording the conversion into it.
func (acc *Accelerator) bf16Operand(i int, name string, t tensor.Tensor) (*buffer, error) {
	src, k, err := acc.weightBuffer(name, t, acc.coop.toBF16)
	if err != nil || t.DType() == tensor.BF16 {
		return src, err
	}
	size := tensor.Size(t.Shape())
	words := f16Words(size)
	dst, err := acc.grow(&acc.coop.operands[i], "bf16 operand", words)
	if err != nil {
		return nil, err
	}
	return dst, acc.run(k, elementwiseGrid(words), []*buffer{src, dst}, []uint32{uint32(words), uint32(size)}, false)
}

// grow returns *b, after replacing it if it's smaller than the given number of
// words.
func (acc *Accelerator) grow(b **buffer, label string, words int) (*buffer, error) {
	if *b != nil && (*b).n >= words {
		return *b, nil
	}
	if err := acc.freeGrown(b); err != nil {
		return nil, err
	}
	n, err := acc.newBuffer(label, words, wgpu.BufferUsageStorage)
	if err != nil {
		return nil, err
	}
	*b = n
	return n, nil
}

// freeGrown releases *b, a buffer from grow, if there is one.
func (acc *Accelerator) freeGrown(b **buffer) error {
	if *b == nil {
		return nil
	}
	if err := acc.sync(); err != nil {
		return err
	}
	acc.evict((*b).id)
	(*b).buf.Release()
	*b = nil
	return nil
}

// SetBF16 sets whether Dense, MatMul and Attention may round their operands to
// bfloat16, as PyTorch's autocast does, where the device has fast hardware
// for that.  (The sums, and results, are still float32.)  It's off at first.
// Gradient operations, and products that are transposed or accumulated as
// gradients are, always use float32.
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
			// An error means the device is lost, which the next operation
			// will report.
			_ = acc.freeGrown(b)
		}
	}
	return acc.coop.matmul != nil
}

// useCoop reports whether a product with the given number of output rows
// should use the cooperative matrix kernels.
func (acc *Accelerator) useCoop(rows int) bool {
	return acc.bf16 && rows >= coopMinRows
}

// denseCoop is Dense on the cooperative matrix kernels.
func (acc *Accelerator) denseCoop(w, x tensor.Tensor, b, y *buffer, batchSize, inputSize, outputSize int) error {
	if batchSize*outputSize == 0 {
		return nil
	}
	bufs, err := acc.bf16Operands("x", x, "w", w)
	if err != nil {
		return err
	}
	return acc.runTiled(acc.coop.dense, batchSize*outputSize,
		ceilDiv(outputSize, coopTileSize), ceilDiv(batchSize, coopTileSize), append(bufs, b, y),
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// matMulCoop is MatMul on the cooperative matrix kernels.
func (acc *Accelerator) matMulCoop(a, b tensor.Tensor, y *buffer, g matmul.Geometry) error {
	k := acc.coop.matmul
	if g.TransB {
		k = acc.coop.matmulTransB
	}
	wgX, wgY := ceilDiv(g.N, coopTileSize), ceilDiv(g.M, coopTileSize)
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

// checkTiles verifies that a grid fits the device's limits.
func (acc *Accelerator) checkTiles(label string, x, y, z int) error {
	if maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension); max(x, y, z) > maxWG {
		return fmt.Errorf("%s dispatch of %dx%dx%d workgroups exceeds device limit of %d per dimension", label, x, y, z, maxWG)
	}
	return nil
}
