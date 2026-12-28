package wgpuops

import (
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/gogpu/gputypes"
)

// The kernels are listed once, in kernelSpecs, which NewAccelerator compiles
// and Kernels exports for other backends that run the same shaders (vkops,
// on Vulkan directly).

// Binding is how a kernel binds one of its buffers.  Binding i of a kernel
// is @group(0) @binding(i) in its shader.
type Binding int

const (
	// ReadOnly is a read-only storage buffer.
	ReadOnly Binding = iota
	// ReadWrite is a read-write storage buffer.
	ReadWrite
	// Uniform is a uniform buffer, the kernel's params.  It's always the
	// last binding.
	Uniform
)

// Kernel is the source of one of this package's compute kernels.  Its
// entry point is "main".
type Kernel struct {
	// Label names the kernel, uniquely.
	Label string

	// WGSL is its source.
	WGSL string

	// Coop is whether it's only for backends with cooperative matrices
	// that multiply bfloat16s (vkops): the conversions of their operands
	// ("f32-to-bf16", "f16-to-bf16", "f8-to-bf16"), and a softmax that rounds
	// to bfloat16 ("softmax-bf16").  wgpuops doesn't use them.
	Coop bool

	// Bindings are the kind of each buffer binding, in order.
	Bindings []Binding
}

// Dispatch geometry that the kernels' callers must match: see the
// unexported constants they're equal to.
const (
	TileSize                      = tileSize
	DenseBigRows                  = denseBigRows
	DenseBigCols                  = denseBigCols
	GemvMaxRows                   = gemvMaxRows
	GemvRowsPerWorkgroup          = gemvRowsPerWorkgroup
	ElementwiseWorkgroupSize      = elementwiseWorkgroupSize
	ElementwiseMaxWorkgroups      = elementwiseMaxWorkgroups
	ColSumAccumulateWorkgroupSize = colSumAccumulateWorkgroupSize
	ColSumAccumulateMaxWorkgroups = colSumAccumulateMaxWorkgroups
	RowKernelMaxWorkgroups        = rowKernelMaxWorkgroups
	DeltaRuleColumns              = deltaRuleColumns
	MaxDeltaRuleDk                = maxDeltaRuleDk
)

// GemvQuantRowsPerWorkgroup is the number of output features each workgroup
// of a block-quantized format's gemv kernel computes.
func GemvQuantRowsPerWorkgroup(dtype tensor.DType) int {
	if _, ok := gemvDecoders32[dtype]; ok {
		return gemvQuant32RowsPerWorkgroup
	}
	return gemvQuantRowsPerWorkgroup
}

// QuantDTypes are the block-quantized formats the kernels read, each of
// which has its own variants of some kernels: Kernels labels them with the
// format's name after a hyphen, as "dense-Q8_0".
func QuantDTypes() []tensor.DType {
	var ds []tensor.DType
	for d := range quantLoads {
		ds = append(ds, d)
	}
	return ds
}

// Kernels returns every kernel's source, including those only other
// backends use (see Kernel.Coop).
func Kernels() []Kernel {
	specs := kernelSpecs()
	out := make([]Kernel, len(specs))
	for i, s := range specs {
		out[i] = s.Kernel
	}
	return out
}

// kernelSpec is a kernel and where NewAccelerator puts it; set is nil for
// the Coop kernels, which it doesn't compile.
type kernelSpec struct {
	Kernel
	set func(acc *Accelerator, k *kernel)
}

// field returns a kernelSpec's set for a field of acc.
func field(f func(acc *Accelerator) **kernel) func(*Accelerator, *kernel) {
	return func(acc *Accelerator, k *kernel) { *f(acc) = k }
}

// kernelSpecs lists every kernel.
func kernelSpecs() []kernelSpec {
	ro, rw, uni := ReadOnly, ReadWrite, Uniform
	var specs []kernelSpec
	add := func(label, wgsl string, f func(acc *Accelerator) **kernel, bindings ...Binding) {
		specs = append(specs, kernelSpec{Kernel{Label: label, WGSL: wgsl, Bindings: bindings}, field(f)})
	}
	add("dense-big", denseBigWGSL, func(a *Accelerator) **kernel { return &a.denseBig.f32 }, ro, ro, ro, rw, uni)
	add("dense-big-f16", denseBigF16WGSL, func(a *Accelerator) **kernel { return &a.denseBig.f16 }, ro, ro, ro, rw, uni)
	add("dense-big-bf16", denseBigBF16WGSL, func(a *Accelerator) **kernel { return &a.denseBig.bf16 }, ro, ro, ro, rw, uni)
	add("dense-big-f8", denseBigF8WGSL, func(a *Accelerator) **kernel { return &a.denseBig.f8 }, ro, ro, ro, rw, uni)
	add("gemv", gemvWGSL, func(a *Accelerator) **kernel { return &a.gemvF32 }, ro, ro, ro, rw, uni)
	add("gemv-f16", gemvF16WGSL, func(a *Accelerator) **kernel { return &a.gemvF16 }, ro, ro, ro, rw, uni)
	add("gemv-bf16", gemvBF16WGSL, func(a *Accelerator) **kernel { return &a.gemvBF16 }, ro, ro, ro, rw, uni)
	add("gemv-f8", gemvF8WGSL, func(a *Accelerator) **kernel { return &a.gemvF8 }, ro, ro, ro, rw, uni)
	add("djdx-f16", djdxF16WGSL, func(a *Accelerator) **kernel { return &a.djdxF16 }, ro, ro, rw, uni)
	add("embedding-f16", embeddingF16WGSL, func(a *Accelerator) **kernel { return &a.embeddingF16 }, ro, ro, rw, uni)
	add("djdx-bf16", djdxBF16WGSL, func(a *Accelerator) **kernel { return &a.djdxBF16 }, ro, ro, rw, uni)
	add("embedding-bf16", embeddingBF16WGSL, func(a *Accelerator) **kernel { return &a.embeddingBF16 }, ro, ro, rw, uni)
	add("djdx-f8", djdxF8WGSL, func(a *Accelerator) **kernel { return &a.djdxF8 }, ro, ro, rw, uni)
	add("embedding-f8", embeddingF8WGSL, func(a *Accelerator) **kernel { return &a.embeddingF8 }, ro, ro, rw, uni)
	add("djdw", djdwWGSL, func(a *Accelerator) **kernel { return &a.djdw }, ro, ro, rw, uni)
	add("djdx", djdxWGSL, func(a *Accelerator) **kernel { return &a.djdx }, ro, ro, rw, uni)
	add("col-sum-accumulate", colSumAccumulateWGSL, func(a *Accelerator) **kernel { return &a.colSumAccumulate }, ro, rw, uni)
	add("col-sum-partial", colSumPartialWGSL, func(a *Accelerator) **kernel { return &a.colSumPartial }, ro, rw, uni)
	add("conv2d", conv2dWGSL, func(a *Accelerator) **kernel { return &a.conv2d }, ro, ro, ro, rw, uni)
	add("conv2d-djdw", conv2dDjdwWGSL, func(a *Accelerator) **kernel { return &a.conv2dDjdw }, ro, ro, rw, uni)
	add("conv2d-djdx", conv2dDjdxWGSL, func(a *Accelerator) **kernel { return &a.conv2dDjdx }, ro, ro, rw, uni)
	add("add", addWGSL, func(a *Accelerator) **kernel { return &a.add }, ro, ro, rw, uni)
	add("add-into", addIntoWGSL, func(a *Accelerator) **kernel { return &a.addInto }, ro, rw, uni)
	add("copy", copyWGSL, func(a *Accelerator) **kernel { return &a.copy }, ro, rw, uni)
	add("relu", reluWGSL, func(a *Accelerator) **kernel { return &a.relu }, ro, rw, uni)
	add("relu-backprop", reluBackpropWGSL, func(a *Accelerator) **kernel { return &a.reluBackprop }, ro, ro, rw, uni)
	add("cross-entropy-grad", crossEntropyGradWGSL, func(a *Accelerator) **kernel { return &a.crossEntropyGrad }, ro, ro, rw, uni)
	add("adam", adamWGSL, func(a *Accelerator) **kernel { return &a.adam }, ro, rw, rw, rw, uni)
	add("embedding", embeddingWGSL, func(a *Accelerator) **kernel { return &a.embedding }, ro, ro, rw, uni)
	add("embedding-djdw", embeddingDjdwWGSL, func(a *Accelerator) **kernel { return &a.embeddingDjdw }, ro, ro, rw, uni)
	add("add-broadcast", addBroadcastWGSL, func(a *Accelerator) **kernel { return &a.addBroadcast }, ro, ro, rw, uni)
	add("mul", mulWGSL, func(a *Accelerator) **kernel { return &a.mul }, ro, ro, rw, uni)
	add("mul-add-into", mulAddIntoWGSL, func(a *Accelerator) **kernel { return &a.mulAddInto }, ro, ro, rw, uni)
	add("col-sum-product-partial", colSumProductPartialWGSL, func(a *Accelerator) **kernel { return &a.colSumProductPartial }, ro, ro, rw, uni)
	add("activation", activationWGSL, func(a *Accelerator) **kernel { return &a.activation }, ro, rw, uni)
	add("activation-backprop", activationBackpropWGSL, func(a *Accelerator) **kernel { return &a.activationBackprop }, ro, ro, rw, uni)
	add("matmul", matmulWGSL, func(a *Accelerator) **kernel { return &a.matmul }, ro, ro, rw, uni)
	add("matmul-small", matmulSmallWGSL, func(a *Accelerator) **kernel { return &a.matmulSmall }, ro, ro, rw, uni)
	add("permute", permuteWGSL, func(a *Accelerator) **kernel { return &a.permute }, ro, rw, uni)
	add("softmax", softmaxWGSL, func(a *Accelerator) **kernel { return &a.softmax }, ro, rw, uni)
	add("softmax-backprop", softmaxBackpropWGSL, func(a *Accelerator) **kernel { return &a.softmaxBackprop }, ro, ro, rw, uni)
	add("normalize", normalizeWGSL, func(a *Accelerator) **kernel { return &a.normalize }, ro, rw, uni)
	add("normalize-mul", normalizeMulWGSL, func(a *Accelerator) **kernel { return &a.normalizeMul }, ro, ro, rw, uni)
	add("normalize-backprop", normalizeBackpropWGSL, func(a *Accelerator) **kernel { return &a.normalizeBackprop }, ro, ro, rw, uni)
	add("slice", sliceWGSL, func(a *Accelerator) **kernel { return &a.slice }, ro, rw, uni)
	add("rope", ropeWGSL, func(a *Accelerator) **kernel { return &a.rope }, ro, ro, ro, rw, uni)
	add("delta-rule", deltaRuleWGSL(false), func(a *Accelerator) **kernel { return &a.deltaRule }, ro, ro, ro, ro, ro, rw, uni)
	add("delta-rule-state", deltaRuleWGSL(true), func(a *Accelerator) **kernel { return &a.deltaRuleState }, ro, ro, ro, ro, ro, rw, rw, uni)
	add("lstm", lstmWGSL, func(a *Accelerator) **kernel { return &a.lstm }, ro, ro, rw, uni)

	// The block-quantized variants, of the kernels that read w at the given
	// index expressions.
	for _, q := range []struct {
		label    string
		wgsl     string
		reads    []string
		dst      func(acc *Accelerator) *quantKernels
		bindings []Binding
	}{
		{"dense", denseWGSL, []string{denseWRead}, func(a *Accelerator) *quantKernels { return &a.denseQ }, []Binding{ro, ro, ro, rw, uni}},
		{"djdx", djdxWGSL, []string{djdxWRead}, func(a *Accelerator) *quantKernels { return &a.djdxQ }, []Binding{ro, ro, rw, uni}},
		{"embedding", embeddingWGSL, []string{embeddingWRead}, func(a *Accelerator) *quantKernels { return &a.embeddingQ }, []Binding{ro, ro, rw, uni}},
		{"to-bf16", toBF16WGSL, []string{"j", "j + 1u"}, func(a *Accelerator) *quantKernels { return &a.toBF16Q }, []Binding{ro, rw, uni}},
		{"to-f32", toF32WGSL, []string{"i"}, func(a *Accelerator) *quantKernels { return &a.toF32Q }, []Binding{ro, rw, uni}},
	} {
		for _, dtype := range QuantDTypes() {
			specs = append(specs, kernelSpec{
				Kernel{Label: q.label + "-" + dtype.String(), WGSL: w16Variant(q.wgsl, quantLoads[dtype], q.reads...), Bindings: q.bindings},
				quantSetter(q.dst, dtype),
			})
		}
	}
	for _, dtype := range QuantDTypes() {
		src := gemvQuantWGSL + gemvDecoders[dtype]
		if _, ok := gemvDecoders32[dtype]; ok {
			src = gemvQuant32WGSL(dtype, gemvQuant32Lanes, gemvQuant32Rows)
		}
		specs = append(specs, kernelSpec{
			Kernel{Label: "gemv-" + dtype.String(), WGSL: src, Bindings: []Binding{ro, ro, ro, rw, uni}},
			quantSetter(func(a *Accelerator) *quantKernels { return &a.gemvQ }, dtype),
		})
	}

	// The conversions to bfloat16 that only cooperative matrix kernels use.
	reads := []string{"j", "j + 1u"}
	for _, k := range []struct{ label, wgsl string }{
		{"f32-to-bf16", toBF16WGSL},
		{"f16-to-bf16", w16Variant(toBF16WGSL, loadF16WGSL, reads...)},
		{"f8-to-bf16", w16Variant(toBF16WGSL, loadF8E4M3WGSL, reads...)},
		{"softmax-bf16", softmaxBF16WGSL},
	} {
		specs = append(specs, kernelSpec{Kernel{Label: k.label, WGSL: k.wgsl, Coop: true, Bindings: []Binding{ro, rw, uni}}, nil})
	}
	return specs
}

// quantSetter returns a kernelSpec's set for the dtype variant in a field of
// acc.
func quantSetter(f func(acc *Accelerator) *quantKernels, dtype tensor.DType) func(*Accelerator, *kernel) {
	return func(acc *Accelerator, k *kernel) {
		ks := f(acc)
		if *ks == nil {
			*ks = quantKernels{}
		}
		(*ks)[dtype] = k
	}
}

// bindingType is b as WebGPU's binding type.
func (b Binding) bindingType() gputypes.BufferBindingType {
	switch b {
	case ReadOnly:
		return gputypes.BufferBindingTypeReadOnlyStorage
	case ReadWrite:
		return gputypes.BufferBindingTypeStorage
	}
	return gputypes.BufferBindingTypeUniform
}
