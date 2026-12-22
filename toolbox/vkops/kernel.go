package vkops

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/vkops/vk"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
	"github.com/gogpu/naga"
	"github.com/gogpu/naga/backend"
	"github.com/gogpu/naga/spirv"
)

// kernel is a compute pipeline whose bindings are pushed as descriptors:
// one set, binding i of which is the kernel's buffer i.
type kernel struct {
	label    string
	bindings []wgpuops.Binding
	module   vk.ShaderModule
	setl     vk.DescriptorSetLayout
	layout   vk.PipelineLayout
	pipeline vk.Pipeline
}

// spirvOptions are the options naga compiles WGSL to SPIR-V with: WGSL's
// semantics (bounds checks that keep indices in range, as WebGPU requires,
// zeroed workgroup memory) for a Vulkan 1.2 device.
func spirvOptions(dev *device) spirv.Options {
	zero := backend.ZeroInitWorkgroupPolyfill
	if dev.zeroInitWorkgroup {
		zero = backend.ZeroInitWorkgroupNative
	}
	return spirv.Options{
		Version:                       spirv.Version1_5,
		ZeroInitializeWorkgroupMemory: zero,
		BoundsCheckPolicies: backend.BoundsCheckPolicies{
			Index:  backend.BoundsCheckRestrict,
			Buffer: backend.BoundsCheckRestrict,
		},
	}
}

// compileAll compiles the WGSL kernels among srcs to SPIR-V, in parallel,
// returning the SPIR-V of each (or its own SPIR-V).
func compileAll(dev *device, srcs []source) ([][]uint32, error) {
	out := make([][]uint32, len(srcs))
	errs := make([]error, len(srcs))
	opts := naga.CompileOptions{SPIRV: spirvOptions(dev)}
	var wg sync.WaitGroup
	sem := make(chan struct{}, runtime.GOMAXPROCS(0))
	for i, src := range srcs {
		if src.WGSL == "" {
			out[i] = src.SPIRV
			continue
		}
		wg.Go(func() {
			sem <- struct{}{}
			defer func() { <-sem }()
			b, err := naga.CompileWithOptions(src.WGSL, opts)
			if err != nil {
				errs[i] = fmt.Errorf("while compiling %s: %w", src.Label, err)
				return
			}
			words := make([]uint32, len(b)/4)
			for j := range words {
				words[j] = binary.LittleEndian.Uint32(b[4*j:])
			}
			out[i] = words
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// newKernels creates the pipelines for srcs, whose SPIR-V is code, in
// parallel: creating a pipeline compiles its SPIR-V for the GPU, which can
// take most of a second (the cooperative matrix kernels).  It returns the
// kernels it created, by index in srcs, with nil for those it didn't, even
// if there's an error.
func newKernels(dev *device, srcs []source, code [][]uint32) ([]*kernel, error) {
	// The SPIR-V kernels are the slowest to compile, so they start first,
	// rather than finishing last.
	order := make([]int, len(srcs))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		return cmp.Compare(len(srcs[b].SPIRV), len(srcs[a].SPIRV))
	})
	ks := make([]*kernel, len(srcs))
	errs := make([]error, len(srcs))
	next := make(chan int, len(order))
	for _, i := range order {
		next <- i
	}
	close(next)
	var wg sync.WaitGroup
	for range min(runtime.GOMAXPROCS(0), len(srcs)) {
		wg.Go(func() {
			for i := range next {
				ks[i], errs[i] = newKernel(dev, srcs[i], code[i])
			}
		})
	}
	wg.Wait()
	return ks, errors.Join(errs...)
}

// newKernel creates the pipeline for src, whose SPIR-V is code.  Vulkan
// lets it run on several goroutines at once: none of the objects it passes
// to Vulkan are shared.
func newKernel(dev *device, src source, code []uint32) (_ *kernel, retErr error) {
	d := dev.d
	k := &kernel{label: src.Label, bindings: src.Bindings}
	defer func() {
		if retErr != nil {
			k.release(d)
		}
	}()
	var err error
	if k.module, err = d.CreateShaderModule(code); err != nil {
		return nil, fmt.Errorf("while creating %s shader module: %w", k.label, err)
	}
	bindings := make([]vk.DescriptorSetLayoutBinding, len(src.Bindings))
	for i, b := range src.Bindings {
		bindings[i] = vk.DescriptorSetLayoutBinding{
			Binding:         uint32(i),
			DescriptorType:  descriptorType(b),
			DescriptorCount: 1,
			StageFlags:      vk.ShaderStageComputeBit,
		}
	}
	k.setl, err = d.CreateDescriptorSetLayout(&vk.DescriptorSetLayoutCreateInfo{
		SType:        vk.StructureTypeDescriptorSetLayoutCreateInfo,
		Flags:        vk.DescriptorSetLayoutCreatePushDescriptorBit,
		BindingCount: uint32(len(bindings)),
		PBindings:    &bindings[0],
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s descriptor set layout: %w", k.label, err)
	}
	k.layout, err = d.CreatePipelineLayout(&vk.PipelineLayoutCreateInfo{
		SType:          vk.StructureTypePipelineLayoutCreateInfo,
		SetLayoutCount: 1,
		PSetLayouts:    &k.setl,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s pipeline layout: %w", k.label, err)
	}
	stage := vk.PipelineShaderStageCreateInfo{
		SType:  vk.StructureTypePipelineShaderStageCreateInfo,
		Stage:  vk.ShaderStageComputeBit,
		Module: k.module,
		PName:  vk.CString("main"),
	}
	if src.SPIRV != nil && src.Coop {
		// The cooperative matrix kernels are written for full subgroups of
		// 32, which Vulkan requires before SPIR-V 1.6 anyway.
		stage.Flags = vk.PipelineShaderStageCreateRequireFullSubgroupsBit
		stage.PNext = unsafe.Pointer(&vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo{
			SType:                vk.StructureTypePipelineShaderStageRequiredSubgroupSizeCreateInfo,
			RequiredSubgroupSize: coopSubgroupSize,
		})
	}
	k.pipeline, err = d.CreateComputePipeline(0, &vk.ComputePipelineCreateInfo{
		SType:             vk.StructureTypeComputePipelineCreateInfo,
		Stage:             stage,
		Layout:            k.layout,
		BasePipelineIndex: -1,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s compute pipeline: %w", k.label, err)
	}
	return k, nil
}

func descriptorType(b wgpuops.Binding) uint32 {
	if b == wgpuops.Uniform {
		return vk.DescriptorTypeUniformBuffer
	}
	return vk.DescriptorTypeStorageBuffer
}

func (k *kernel) release(d *vk.DeviceFuncs) {
	if k.pipeline != 0 {
		d.DestroyPipeline(k.pipeline)
	}
	if k.layout != 0 {
		d.DestroyPipelineLayout(k.layout)
	}
	if k.setl != 0 {
		d.DestroyDescriptorSetLayout(k.setl)
	}
	if k.module != 0 {
		d.DestroyShaderModule(k.module)
	}
	*k = kernel{label: k.label}
}

// checkAliasing verifies that no buffer bound read-write in bufs is also
// bound elsewhere.  (Vulkan would allow it, but the WGSL kernels assume
// otherwise, and the Accelerator interface forbids it.)
func (k *kernel) checkAliasing(bufs []*buffer) error {
	for i, b := range bufs {
		if k.bindings[i] != wgpuops.ReadWrite {
			continue
		}
		for j, other := range bufs {
			if j != i && other.id == b.id {
				return fmt.Errorf("%s: output tensor (binding %d) must not also be an input (binding %d)", k.label, i, j)
			}
		}
	}
	return nil
}
