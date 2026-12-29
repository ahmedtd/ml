package vkops

import (
	"embed"
	"encoding/binary"
	"fmt"
	"math"
	"slices"

	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// Cooperative matrices are GPU hardware for multiplying small matrices, such
// as NVIDIA's tensor cores.  On an RTX 5080 they multiply large matrices
// several times as fast as the WGSL kernels, but only in 16-bit precision.
//
// WGSL can't express them, so these kernels are GLSL (spirv/coopmat.comp),
// compiled to SPIR-V ahead of time.  They need VK_KHR_cooperative_matrix with
// bfloat16 (see coopRequirements), and full subgroups of 32, NVIDIA's size.
//
// The kernels multiply bfloat16s, so operands in other formats are converted
// first, by WGSL kernels (wgpuops.Kernels' Coop ones), into a scratch buffer
// per operand; or, for the dense kernels' w, as they're loaded, by the
// kernel.  (Vulkan doesn't allow the matrices themselves to be converted
// from fp8 to bfloat16: none of the driver's configurations of the
// extension allows for that.)

//go:generate python3 spirv/compile.py

//go:embed spirv
var spirvFS embed.FS

// coopTileSize is the edge length of the output tile computed by each
// workgroup of the cooperative matrix kernels.
const coopTileSize = 128

// denseFormats are the formats of w that the dense kernels read directly,
// converting them as they load them, and denseSPIRV their SPIR-V files.
var (
	denseFormats = [...]tensor.DType{tensor.BF16, tensor.F16, tensor.F8E4M3, tensor.F8B128}
	denseSPIRV   = [...]string{"dense", "dense-f16", "dense-f8", "dense-f8b128"}
)

// denseFusedMaxRows is, for each of denseFormats, the most rows of x for
// which the dense kernel converts w itself.  That saves writing and reading a
// converted copy, but each tile of 128 rows converts w again, so with more
// rows it's faster to convert w first.  The limits are from an RTX 5080
// (BenchmarkDenseFused): converting F8B128's blocks costs the most.  A
// variable, so that tests can try both ways.
var denseFusedMaxRows = [...]int{math.MaxInt, 1024, 2048, 512}

// source is a kernel's source: its WGSL, from wgpuops.Kernels, or SPIR-V.
type source struct {
	wgpuops.Kernel
	// SPIRV is the cooperative matrix kernels' SPIR-V.
	SPIRV []uint32
}

// coopSources returns the cooperative matrix kernels' SPIR-V.
func coopSources() ([]source, error) {
	ro, rw, uni := wgpuops.ReadOnly, wgpuops.ReadWrite, wgpuops.Uniform
	files := []struct {
		name     string
		bindings []wgpuops.Binding
	}{
		{"matmul", []wgpuops.Binding{ro, ro, rw, uni}},
		{"matmul-transb", []wgpuops.Binding{ro, ro, rw, uni}},
		{"matmul-acc", []wgpuops.Binding{ro, ro, rw, uni}},
		{"matmul-acc-transa", []wgpuops.Binding{ro, ro, rw, uni}},
		{"matmul-acc-transb", []wgpuops.Binding{ro, ro, rw, uni}},
	}
	for _, name := range denseSPIRV {
		files = append(files, struct {
			name     string
			bindings []wgpuops.Binding
		}{name, []wgpuops.Binding{ro, ro, ro, rw, uni}})
	}
	var srcs []source
	for _, f := range files {
		b, err := spirvFS.ReadFile("spirv/" + f.name + ".spv")
		if err != nil {
			return nil, err
		}
		if len(b)%4 != 0 {
			return nil, fmt.Errorf("spirv/%s.spv isn't a whole number of words", f.name)
		}
		words := make([]uint32, len(b)/4)
		for i := range words {
			words[i] = binary.LittleEndian.Uint32(b[4*i:])
		}
		srcs = append(srcs, source{wgpuops.Kernel{Label: "coop-" + f.name, Coop: true, Bindings: f.bindings}, words})
	}
	return srcs, nil
}

// coopMinRows is the fewest rows of output for which the cooperative matrix
// kernels are used.  A workgroup computes coopTileSize rows even if there
// are fewer, so for very few rows the WGSL kernels do less work.
const coopMinRows = 16

// coopKernels are the cooperative matrix kernels, and those that convert
// their operands.  They're nil if the device doesn't support them.
type coopKernels struct {
	matmul, matmulTransB *kernel

	// These add to their output, as gradients are.
	matmulAcc, matmulAccTransA, matmulAccTransB *kernel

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

// matmulFor returns the kernel for products with p's transposes and
// accumulation, or nil if there isn't one: a transposed a is only for
// gradients, and both transposed is only for gradients of those.
func (k *coopKernels) matmulFor(p matmul.Params) *kernel {
	switch [3]bool{p.TransA, p.TransB, p.Accumulate} {
	case [3]bool{false, false, false}:
		return k.matmul
	case [3]bool{false, true, false}:
		return k.matmulTransB
	case [3]bool{false, false, true}:
		return k.matmulAcc
	case [3]bool{true, false, true}:
		return k.matmulAccTransA
	case [3]bool{false, true, true}:
		return k.matmulAccTransB
	}
	return nil
}

// SetBF16 sets whether Dense, MatMul, Attention, BackpropDjdw and
// BackpropDjdx may round their operands to bfloat16, as PyTorch's autocast
// does, where the device has cooperative matrices (see DeviceInfo).  The
// sums, and results, are still float32, so gradients accumulate in float32.
// It's off at first.  Convolutions, and the products that matmulFor has no
// kernel for, always use float32.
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
// should use the cooperative matrix kernels.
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

// denseCoop is Dense on the cooperative matrix kernels.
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
		ceilDiv(outputSize, coopTileSize), ceilDiv(batchSize, coopTileSize), append(bufs, b, y),
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// matMulCoop is MatMul on k, a cooperative matrix kernel from matmulFor.
func (acc *Accelerator) matMulCoop(k *kernel, a, b tensor.Tensor, y *buffer, g matmul.Geometry) error {
	wgX, wgY := ceilDiv(g.N, coopTileSize), ceilDiv(g.M, coopTileSize)
	if err := acc.checkTiles(k.label, wgX, wgY, g.Batch); err != nil {
		return err
	}
	bufs, err := acc.bf16Operands("a", a, "b", b)
	if err != nil {
		return err
	}
	aStride := g.K
	if g.TransA {
		aStride = g.M
	}
	return acc.run(k, grid{uint32(wgX), uint32(wgY), uint32(g.Batch)}, append(bufs, y),
		[]uint32{uint32(g.M), uint32(g.K), uint32(g.N), math.Float32bits(g.EffectiveScale()),
			uint32(g.M * g.K), 0, uint32(aStride), uint32(g.M * g.N), 0}, false)
}
