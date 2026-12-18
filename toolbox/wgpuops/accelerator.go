// Package wgpuops implements tensor operations on the GPU using WebGPU
// (github.com/gogpu/wgpu).
//
// Tensors live in GPU storage buffers.  Operations are recorded into a
// pending command encoder rather than run immediately; the encoder is
// submitted when the host needs to see results (Download), must not race
// ahead of queued work (Upload, AdamUpdate), or has recorded enough to keep
// the GPU busy.  So a typical training step is a handful of submissions, and the GPU and host only synchronize when the
// host downloads something.
//
// The per-operation GPU objects (uniform params buffers, bind groups, and
// scratch buffers) are cached by the tensors and parameters they were made
// for.  A graph of fixed-shape tensors evaluated repeatedly, as in training,
// therefore allocates nothing after its first step.
package wgpuops

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// readbackTimeout bounds how long we wait for the GPU to finish and the
// staging buffer to become mappable.
const readbackTimeout = 30 * time.Second

// Accelerator holds an initialized WebGPU device and queue, the compiled
// compute pipelines for each supported operation, and the tensors allocated
// on it.
//
// An Accelerator must be released with Close when no longer needed.  It is
// not safe for concurrent use.
type Accelerator struct {
	instance *wgpu.Instance
	adapter  *wgpu.Adapter
	device   *wgpu.Device
	queue    *wgpu.Queue
	limits   gputypes.Limits

	djdxF16       *kernel
	embeddingF16  *kernel
	djdxBF16      *kernel
	embeddingBF16 *kernel
	djdxF8        *kernel
	embeddingF8   *kernel
	gemvF32       *kernel
	gemvF16       *kernel
	gemvBF16      *kernel
	gemvF8        *kernel
	// The variants for block-quantized w, by format.
	denseQ, djdxQ, embeddingQ, gemvQ quantKernels
	// toBF16Q convert block-quantized tensors to BF16, into dequant, or
	// the cooperative matrix kernels' operands.
	toBF16Q quantKernels
	dequant *buffer
	// toF32Q convert block-quantized tensors to float32, into dequant32:
	// for F8B128, whose float32 scales BF16 would round.
	toF32Q           quantKernels
	dequant32        *buffer
	djdw             *kernel
	djdx             *kernel
	colSumAccumulate *kernel
	colSumPartial    *kernel
	conv2d           *kernel
	conv2dDjdw       *kernel
	conv2dDjdx       *kernel
	add              *kernel
	addInto          *kernel
	copy             *kernel
	relu             *kernel
	reluBackprop     *kernel
	crossEntropyGrad *kernel
	adam             *kernel
	embedding        *kernel
	embeddingDjdw    *kernel

	addBroadcast         *kernel
	mul                  *kernel
	mulAddInto           *kernel
	colSumProductPartial *kernel
	activation           *kernel
	activationBackprop   *kernel
	matmul               *kernel
	matmulSmall          *kernel
	permute              *kernel
	softmax              *kernel
	softmaxBackprop      *kernel
	normalize            *kernel
	normalizeMul         *kernel
	normalizeBackprop    *kernel
	slice                *kernel
	rope                 *kernel
	deltaRule            *kernel
	deltaRuleState       *kernel

	// denseBig are the variants of denseBigWGSL, by format of w.  Dense
	// decodes block-quantized w to BF16 first, or else uses denseQ.
	denseBig weightKernels

	// coop are the bfloat16 kernels, used if bf16 is set.  See SetBF16.
	coop coopKernels
	bf16 bool

	// scores and probs are Attention's working memory.
	scores, probs *buffer

	// nextID numbers buffers, for cache keys.  IDs are never reused.
	nextID uint64

	// tensors holds every live tensor, by buffer ID.
	tensors map[uint64]*gpuTensor

	// enc is the pending command encoder, or nil if nothing is pending.
	enc *wgpu.CommandEncoder
	// pass is the compute pass open in enc, or nil. Consecutive dispatches
	// share a pass, which costs wgpu much less to record than a pass each;
	// it ends before anything else is recorded.
	pass *wgpu.ComputePassEncoder

	// dispatches counts the dispatches recorded in enc, and transfers is
	// whether any copies or clears were.
	dispatches int
	transfers  bool

	// stages are the staging buffers for large uploads, created when first
	// needed, and nextStage is the one to use next.  See write.
	stages    [2]*wgpu.Buffer
	nextStage int

	// cache holds per-operation GPU objects, by a key naming the kernel,
	// buffer IDs, and params they were made for.  idKeys indexes the keys
	// by the buffer IDs they mention, so that freeing a buffer can evict
	// the entries that refer to it.
	cache  map[string]*cacheEntry
	idKeys map[uint64][]string
	// params are the uniform buffers of the cache's entries that aren't
	// dynamic, by their contents (and kernel), which entries share: an
	// operation that runs on many combinations of buffers with the same
	// params, as experts swapped into a model do, needs only one.
	params map[string]*sharedParams
}

// sharedParams is a params buffer that refs cache entries share.
type sharedParams struct {
	buf  *wgpu.Buffer
	refs int
	key  string
	in   map[string]*sharedParams // the Accelerator's params
}

// buffer is a GPU buffer of float32s with a unique ID.
type buffer struct {
	id  uint64
	buf *wgpu.Buffer
	n   int // number of 32-bit words: float32s, or pairs of F16s
}

// gpuTensor is the tensor.Tensor implementation for Accelerator.
type gpuTensor struct {
	acc   *Accelerator
	shape []int
	dtype tensor.DType
	b     *buffer // nil once freed
}

func (t *gpuTensor) Shape() []int        { return t.shape }
func (t *gpuTensor) DType() tensor.DType { return t.dtype }

// cacheEntry holds GPU objects cached for one operation.
type cacheEntry struct {
	bg *wgpu.BindGroup
	// params is the entry's own params buffer, if it's dynamic, or else
	// shared is the one it shares.
	params  *wgpu.Buffer
	shared  *sharedParams
	scratch *buffer

	// ids are the buffers the entry is indexed under in idKeys.
	ids []uint64
}

// ErrNoAdapter is returned (wrapped) by NewAccelerator when no suitable GPU
// adapter is available, as opposed to a failure to set one up.
var ErrNoAdapter = errors.New("no wgpu adapter available")

// Options configures NewAccelerator.
type Options struct {
	// Adapter is passed through to wgpu.Instance.RequestAdapter.  nil selects
	// the default adapter.  Set ForceFallbackAdapter to use the pure-Go
	// software backend.
	Adapter *wgpu.RequestAdapterOptions
}

// NewAccelerator creates a WebGPU instance, adapter, and device, and compiles
// the compute pipelines used by the operations in this package.
func NewAccelerator(opts *Options) (_ *Accelerator, retErr error) {
	if opts == nil {
		opts = &Options{}
	}

	acc := &Accelerator{
		tensors: map[uint64]*gpuTensor{},
		cache:   map[string]*cacheEntry{},
		idKeys:  map[uint64][]string{},
		params:  map[string]*sharedParams{},
	}
	defer func() {
		if retErr != nil {
			acc.Close()
		}
	}()

	var err error
	acc.instance, err = wgpu.CreateInstance(nil)
	if err != nil {
		return nil, fmt.Errorf("while creating wgpu instance: %w", err)
	}
	acc.adapter, err = acc.instance.RequestAdapter(opts.Adapter)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrNoAdapter, err)
	}
	// Ask for everything the adapter supports, not WebGPU's portable
	// defaults: the default 256 MiB max buffer size is far too small for
	// large models' weights and activations.
	desc := &wgpu.DeviceDescriptor{
		Label:          "wgpuops",
		RequiredLimits: acc.adapter.Limits(),
	}
	coop := coopSupported(acc.adapter)
	if coop {
		desc.RequiredFeatures = coopFeatures
	}
	acc.device, err = acc.adapter.RequestDevice(desc)
	if err != nil {
		return nil, fmt.Errorf("while requesting wgpu device: %w", err)
	}
	acc.queue = acc.device.Queue()
	acc.limits = acc.device.Limits()
	// Some backends report the workgroup count limit of the x dimension
	// alone, which can be far larger than y's and z's (gogpu/wgpu v0.35's
	// Vulkan backend reports 2^31-1 on NVIDIA, whose y and z limits are
	// 65535), and a dispatch past the real limit silently runs only part of
	// its grid.  65535 is WebGPU's default, which every adapter supports.
	acc.limits.MaxComputeWorkgroupsPerDimension = min(acc.limits.MaxComputeWorkgroupsPerDimension, 65535)

	ro := gputypes.BufferBindingTypeReadOnlyStorage
	rw := gputypes.BufferBindingTypeStorage
	uni := gputypes.BufferBindingTypeUniform

	for _, k := range []struct {
		dst      **kernel
		label    string
		wgsl     string
		bindings []gputypes.BufferBindingType
	}{
		{&acc.denseBig.f32, "dense-big", denseBigWGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.denseBig.f16, "dense-big-f16", denseBigF16WGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.denseBig.bf16, "dense-big-bf16", denseBigBF16WGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.denseBig.f8, "dense-big-f8", denseBigF8WGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.gemvF32, "gemv", gemvWGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.gemvF16, "gemv-f16", gemvF16WGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.gemvBF16, "gemv-bf16", gemvBF16WGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.gemvF8, "gemv-f8", gemvF8WGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.djdxF16, "djdx-f16", djdxF16WGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.embeddingF16, "embedding-f16", embeddingF16WGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.djdxBF16, "djdx-bf16", djdxBF16WGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.embeddingBF16, "embedding-bf16", embeddingBF16WGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.djdxF8, "djdx-f8", djdxF8WGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.embeddingF8, "embedding-f8", embeddingF8WGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.djdw, "djdw", djdwWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.djdx, "djdx", djdxWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.colSumAccumulate, "col-sum-accumulate", colSumAccumulateWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.colSumPartial, "col-sum-partial", colSumPartialWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.conv2d, "conv2d", conv2dWGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.conv2dDjdw, "conv2d-djdw", conv2dDjdwWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.conv2dDjdx, "conv2d-djdx", conv2dDjdxWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.add, "add", addWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.addInto, "add-into", addIntoWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.copy, "copy", copyWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.relu, "relu", reluWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.reluBackprop, "relu-backprop", reluBackpropWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.crossEntropyGrad, "cross-entropy-grad", crossEntropyGradWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.adam, "adam", adamWGSL, []gputypes.BufferBindingType{ro, rw, rw, rw, uni}},
		{&acc.embedding, "embedding", embeddingWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.embeddingDjdw, "embedding-djdw", embeddingDjdwWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.addBroadcast, "add-broadcast", addBroadcastWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.mul, "mul", mulWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.mulAddInto, "mul-add-into", mulAddIntoWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.colSumProductPartial, "col-sum-product-partial", colSumProductPartialWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.activation, "activation", activationWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.activationBackprop, "activation-backprop", activationBackpropWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.matmul, "matmul", matmulWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.matmulSmall, "matmul-small", matmulSmallWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.permute, "permute", permuteWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.softmax, "softmax", softmaxWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.softmaxBackprop, "softmax-backprop", softmaxBackpropWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.normalize, "normalize", normalizeWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.normalizeMul, "normalize-mul", normalizeMulWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.normalizeBackprop, "normalize-backprop", normalizeBackpropWGSL, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.slice, "slice", sliceWGSL, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.rope, "rope", ropeWGSL, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.deltaRule, "delta-rule", deltaRuleWGSL(false), []gputypes.BufferBindingType{ro, ro, ro, ro, ro, rw, uni}},
		{&acc.deltaRuleState, "delta-rule-state", deltaRuleWGSL(true), []gputypes.BufferBindingType{ro, ro, ro, ro, ro, rw, rw, uni}},
	} {
		*k.dst, err = newKernel(acc.device, &wgpu.ShaderModuleDescriptor{Label: k.label, WGSL: k.wgsl}, k.bindings...)
		if err != nil {
			return nil, err
		}
	}
	for _, k := range []struct {
		dst      *quantKernels
		label    string
		wgsl     string
		reads    []string
		bindings []gputypes.BufferBindingType
	}{
		{&acc.denseQ, "dense", denseWGSL, []string{denseWRead}, []gputypes.BufferBindingType{ro, ro, ro, rw, uni}},
		{&acc.djdxQ, "djdx", djdxWGSL, []string{djdxWRead}, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.embeddingQ, "embedding", embeddingWGSL, []string{embeddingWRead}, []gputypes.BufferBindingType{ro, ro, rw, uni}},
		{&acc.toBF16Q, "to-bf16", toBF16WGSL, []string{"j", "j + 1u"}, []gputypes.BufferBindingType{ro, rw, uni}},
		{&acc.toF32Q, "to-f32", toF32WGSL, []string{"i"}, []gputypes.BufferBindingType{ro, rw, uni}},
	} {
		if *k.dst, err = acc.newQuantKernels(k.label, k.wgsl, k.reads, k.bindings...); err != nil {
			return nil, err
		}
	}
	if acc.gemvQ, err = acc.newGemvQuantKernels(ro, ro, ro, rw, uni); err != nil {
		return nil, err
	}
	if coop {
		if err := acc.newCoopKernels(); err != nil {
			return nil, err
		}
	}

	return acc, nil
}

func (acc *Accelerator) kernels() []*kernel {
	var ks []*kernel
	for _, q := range []quantKernels{acc.denseQ, acc.djdxQ, acc.embeddingQ, acc.gemvQ, acc.toBF16Q, acc.toF32Q} {
		for _, k := range q {
			ks = append(ks, k)
		}
	}
	return append(append(ks, acc.coop.all()...),
		acc.djdw, acc.djdx, acc.colSumAccumulate, acc.colSumPartial,
		acc.conv2d, acc.conv2dDjdw, acc.conv2dDjdx, acc.add, acc.addInto,
		acc.relu, acc.reluBackprop, acc.crossEntropyGrad, acc.adam,
		acc.embedding, acc.embeddingDjdw,
		acc.addBroadcast, acc.mul, acc.mulAddInto, acc.colSumProductPartial,
		acc.activation, acc.activationBackprop, acc.matmul, acc.matmulSmall, acc.permute,
		acc.softmax, acc.softmaxBackprop, acc.normalize, acc.normalizeMul, acc.normalizeBackprop,
		acc.djdxF16, acc.embeddingF16,
		acc.djdxBF16, acc.embeddingBF16,
		acc.djdxF8, acc.embeddingF8,
		acc.gemvF32, acc.gemvF16, acc.gemvBF16, acc.gemvF8,
		acc.denseBig.f32, acc.denseBig.f16, acc.denseBig.bf16, acc.denseBig.f8,
		acc.slice, acc.rope, acc.deltaRule, acc.deltaRuleState, acc.copy,
	)
}

// grown returns the buffers that grow as needed.  See grow.
func (acc *Accelerator) grown() []**buffer {
	o := &acc.coop.operands
	return []**buffer{&o[0], &o[1], &o[2], &acc.scores, &acc.probs, &acc.dequant, &acc.dequant32}
}

// AdapterInfo describes the adapter the Accelerator is running on.
func (acc *Accelerator) AdapterInfo() gputypes.AdapterInfo {
	return acc.adapter.Info()
}

// AvailableMemory estimates how many more bytes of GPU memory can be
// allocated, allowing for other programs' use.  ok is false if that's unknown:
// it needs a wgpu with Adapter.AvailableDeviceMemory, which no release of
// gogpu/wgpu has yet.
func (acc *Accelerator) AvailableMemory() (bytes uint64, ok bool) {
	a, ok := any(acc.adapter).(interface{ AvailableDeviceMemory() (uint64, bool) })
	if !ok {
		return 0, false
	}
	return a.AvailableDeviceMemory()
}

// Close releases all GPU resources held by the Accelerator, including all of
// its tensors.
func (acc *Accelerator) Close() {
	if acc.device != nil {
		// Let in-flight work finish before releasing what it uses.
		_ = acc.flush()
		_ = acc.device.WaitIdle()
	}
	for key, e := range acc.cache {
		e.release()
		delete(acc.cache, key)
	}
	clear(acc.idKeys)
	for id, t := range acc.tensors {
		t.b.buf.Release()
		t.b = nil
		delete(acc.tensors, id)
	}
	for _, b := range acc.grown() {
		if *b != nil {
			(*b).buf.Release()
			*b = nil
		}
	}
	for i, s := range acc.stages {
		if s != nil {
			s.Release()
			acc.stages[i] = nil
		}
	}
	for _, k := range acc.kernels() {
		if k != nil {
			k.release()
		}
	}
	acc.djdw, acc.djdx, acc.colSumAccumulate, acc.colSumPartial = nil, nil, nil, nil
	acc.conv2d, acc.conv2dDjdw, acc.conv2dDjdx, acc.add, acc.addInto = nil, nil, nil, nil, nil
	acc.relu, acc.reluBackprop, acc.crossEntropyGrad, acc.adam = nil, nil, nil, nil
	if acc.device != nil {
		acc.device.Release()
		acc.device = nil
		acc.queue = nil
	}
	if acc.adapter != nil {
		acc.adapter.Release()
		acc.adapter = nil
	}
	if acc.instance != nil {
		acc.instance.Release()
		acc.instance = nil
	}
}

// newBuffer creates a storage buffer of n float32s.  Small and empty buffers
// get at least 16 bytes, since empty buffers can't be bound.
func (acc *Accelerator) newBuffer(label string, n int, usage gputypes.BufferUsage) (*buffer, error) {
	if err := acc.checkBindingSize(label, n); err != nil {
		return nil, err
	}
	b, err := acc.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: label,
		Size:  uint64(max(n, 4)) * 4,
		Usage: usage,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s buffer: %w", label, err)
	}
	acc.nextID++
	return &buffer{id: acc.nextID, buf: b, n: n}, nil
}

// Alloc allocates a zero-filled tensor.
func (acc *Accelerator) Alloc(shape ...int) (tensor.Tensor, error) {
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	b, err := acc.newBuffer("tensor", tensor.Size(shape), wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	// WebGPU zero-initializes buffers, but clear it explicitly rather than
	// depend on every backend getting that right.
	if err := acc.clearBuffer(b.buf); err != nil {
		b.buf.Release()
		return nil, err
	}

	t := &gpuTensor{acc: acc, shape: append([]int(nil), shape...), dtype: tensor.F32, b: b}
	acc.tensors[b.id] = t
	return t, nil
}

// Free releases t's buffer.  It waits for the GPU to go idle first, so that
// no queued operation still uses the buffer; it is meant for occasional
// cleanup, not for use inside a training loop.
func (acc *Accelerator) Free(t tensor.Tensor) {
	gt, ok := t.(*gpuTensor)
	if !ok || gt == nil || gt.acc != acc || gt.b == nil {
		return
	}
	_ = acc.sync()
	acc.evict(gt.b.id)
	gt.b.buf.Release()
	delete(acc.tensors, gt.b.id)
	gt.b = nil
}

// Reshape gives t's buffer a new shape, without copying.
func (acc *Accelerator) Reshape(t tensor.Tensor, shape ...int) (tensor.Tensor, error) {
	b, err := acc.anyBuffer("t", t)
	if err != nil {
		return nil, err
	}
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	gt := t.(*gpuTensor)
	if tensor.Size(shape) != tensor.Size(gt.shape) {
		return nil, fmt.Errorf("can't reshape %v to %v: they have different sizes", gt.shape, shape)
	}
	if gt.dtype.IsQuant() {
		if _, err := gt.dtype.QuantBytes(shape); err != nil {
			return nil, err
		}
	}
	// Cached bind groups stay valid: their keys include the shape-derived
	// parameters.
	out := &gpuTensor{acc: acc, shape: slices.Clone(shape), dtype: gt.dtype, b: b}
	gt.b = nil
	acc.tensors[b.id] = out
	return out, nil
}

// Upload copies src into dst.
func (acc *Accelerator) Upload(dst tensor.Tensor, src *array.AF32) error {
	d, err := acc.buffer("dst", dst)
	if err != nil {
		return err
	}
	if err := array.CheckShape("src", src, dst.Shape()...); err != nil {
		return err
	}
	if len(src.V) == 0 {
		return nil
	}
	return acc.write(d, 0, f32Bytes(src.V))
}

// Download copies src into dst, waiting for queued operations to finish.
func (acc *Accelerator) Download(dst *array.AF32, src tensor.Tensor) error {
	s, err := acc.anyBuffer("src", src)
	if err != nil {
		return err
	}
	if err := array.CheckShape("dst", dst, src.Shape()...); err != nil {
		return err
	}
	if len(dst.V) == 0 {
		return nil
	}
	if src.DType().Is16() {
		return acc.download16(dst, s, src.DType())
	}
	if src.DType() == tensor.F8E4M3 {
		return acc.download8(dst, s)
	}
	if src.DType().IsQuant() {
		return acc.downloadQuant(dst, s, src.DType())
	}
	return acc.copyOut(dst.V, s)
}

// copyOut copies the first len(dst) words of s into dst, waiting for queued
// operations to finish.
func (acc *Accelerator) copyOut(dst []float32, s *buffer) error {
	size := uint64(len(dst)) * 4
	staging, err := acc.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "download staging",
		Size:  size,
		Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst,
	})
	if err != nil {
		return fmt.Errorf("while creating staging buffer: %w", err)
	}
	defer staging.Release()

	if err := acc.copyBuffer(staging, s.buf, size); err != nil {
		return err
	}
	if err := acc.flush(); err != nil {
		return err
	}
	return readback(staging, dst)
}

// buffer returns the buffer of t, which must be a live F32 tensor of acc.
func (acc *Accelerator) buffer(name string, t tensor.Tensor) (*buffer, error) {
	b, err := acc.anyBuffer(name, t)
	if err != nil {
		return nil, err
	}
	if t.DType() != tensor.F32 {
		return nil, fmt.Errorf("%s is %v, but this operand must be F32", name, t.DType())
	}
	return b, nil
}

// anyBuffer returns the buffer of t, which must be a live tensor of acc of
// any dtype.
func (acc *Accelerator) anyBuffer(name string, t tensor.Tensor) (*buffer, error) {
	gt, ok := t.(*gpuTensor)
	if !ok || gt == nil {
		return nil, fmt.Errorf("%s (%T) was not allocated by a wgpuops.Accelerator", name, t)
	}
	if gt.acc != acc {
		return nil, fmt.Errorf("%s was allocated by a different wgpuops.Accelerator", name)
	}
	if gt.b == nil {
		return nil, fmt.Errorf("%s has been freed", name)
	}
	return gt.b, nil
}

// buffers is buffer for several tensors at once; names and ts are parallel.
func (acc *Accelerator) buffers(names []string, ts ...tensor.Tensor) ([]*buffer, error) {
	out := make([]*buffer, len(ts))
	for i, t := range ts {
		b, err := acc.buffer(names[i], t)
		if err != nil {
			return nil, err
		}
		out[i] = b
	}
	return out, nil
}

// encoder returns the pending command encoder, creating it if needed.
func (acc *Accelerator) encoder() (*wgpu.CommandEncoder, error) {
	if err := acc.endPass(); err != nil {
		return nil, err
	}
	if acc.enc == nil {
		enc, err := acc.device.CreateCommandEncoder(nil)
		if err != nil {
			return nil, fmt.Errorf("while creating command encoder: %w", err)
		}
		acc.enc = enc
	}
	return acc.enc, nil
}

// computePass returns the open compute pass, beginning one if needed.
func (acc *Accelerator) computePass() (*wgpu.ComputePassEncoder, error) {
	if acc.pass != nil {
		return acc.pass, nil
	}
	enc, err := acc.encoder()
	if err != nil {
		return nil, err
	}
	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		return nil, fmt.Errorf("while beginning compute pass: %w", err)
	}
	acc.pass = pass
	return pass, nil
}

// endPass ends the open compute pass, if any.
func (acc *Accelerator) endPass() error {
	if acc.pass == nil {
		return nil
	}
	pass := acc.pass
	acc.pass = nil
	if err := pass.End(); err != nil {
		return fmt.Errorf("while ending compute pass: %w", err)
	}
	return nil
}

// flush submits the pending commands, if any, without waiting for them.
func (acc *Accelerator) flush() error {
	if err := acc.endPass(); err != nil {
		acc.discard()
		return err
	}
	if acc.enc == nil {
		return nil
	}
	enc := acc.enc
	acc.enc = nil
	acc.dispatches, acc.transfers = 0, false
	cmd, err := enc.Finish()
	if err != nil {
		return fmt.Errorf("while finishing command encoder: %w", err)
	}
	if _, err := acc.queue.Submit(cmd); err != nil {
		return fmt.Errorf("while submitting commands: %w", err)
	}
	return nil
}

// sync submits the pending commands and waits for the GPU to go idle.
func (acc *Accelerator) sync() error {
	if err := acc.flush(); err != nil {
		return err
	}
	if err := acc.device.WaitIdle(); err != nil {
		return fmt.Errorf("while waiting for GPU: %w", err)
	}
	return nil
}

// discard abandons the pending commands after an error while recording.
func (acc *Accelerator) discard() {
	if acc.pass != nil {
		_ = acc.pass.End()
		acc.pass = nil
	}
	if acc.enc != nil {
		acc.enc.DiscardEncoding()
		acc.enc = nil
		acc.dispatches, acc.transfers = 0, false
	}
}

// cacheKey names an operation's GPU objects: the kernel (or other label),
// the buffers it binds, and its params.
func cacheKey(label string, bufs []*buffer, params []uint32) string {
	var sb strings.Builder
	sb.WriteString(label)
	sb.WriteString(" b")
	for _, b := range bufs {
		sb.WriteByte(' ')
		sb.WriteString(strconv.FormatUint(b.id, 10))
	}
	sb.WriteString(" p")
	for _, p := range params {
		sb.WriteByte(' ')
		sb.WriteString(strconv.FormatUint(uint64(p), 10))
	}
	return sb.String()
}

// addCache records a cache entry under key, indexed by the buffers it
// refers to.
func (acc *Accelerator) addCache(key string, bufs []*buffer, e *cacheEntry) {
	acc.cache[key] = e
	for _, b := range bufs {
		if !slices.Contains(e.ids, b.id) {
			e.ids = append(e.ids, b.id)
			acc.idKeys[b.id] = append(acc.idKeys[b.id], key)
		}
	}
}

// evict releases the cache entries that refer to buffer id, and, through
// their scratch buffers, the entries that refer to those.  The caller must
// ensure the GPU no longer uses them.
func (acc *Accelerator) evict(id uint64) {
	keys := acc.idKeys[id]
	delete(acc.idKeys, id)
	for _, key := range keys {
		e, ok := acc.cache[key]
		if !ok {
			continue
		}
		delete(acc.cache, key)
		e.release()
		// Unindex the entry from the other buffers it refers to.
		for _, other := range e.ids {
			if other == id {
				continue
			}
			acc.idKeys[other] = slices.DeleteFunc(acc.idKeys[other], func(k string) bool { return k == key })
			if len(acc.idKeys[other]) == 0 {
				delete(acc.idKeys, other)
			}
		}
		if e.scratch != nil {
			acc.evict(e.scratch.id)
		}
	}
}

func (e *cacheEntry) release() {
	if e.bg != nil {
		e.bg.Release()
	}
	if e.params != nil {
		e.params.Release()
	}
	if p := e.shared; p != nil {
		if p.refs--; p.refs == 0 {
			p.buf.Release()
			delete(p.in, p.key)
		}
	}
	if e.scratch != nil {
		e.scratch.buf.Release()
	}
}

// scratch returns a scratch buffer of n float32s, cached under key (which
// should name the operation and buffers it is for, as from cacheKey) and
// evicted along with any of refs.
func (acc *Accelerator) scratch(key string, refs []*buffer, n int) (*buffer, error) {
	key = "scratch " + key
	if e, ok := acc.cache[key]; ok {
		return e.scratch, nil
	}
	b, err := acc.newBuffer(key, n, wgpu.BufferUsageStorage)
	if err != nil {
		return nil, err
	}
	acc.addCache(key, refs, &cacheEntry{scratch: b})
	return b, nil
}

// run records a dispatch of k over grid g, with bufs bound in order and then
// a uniform buffer holding params.
//
// The bind group and params buffer are cached.  If dynamic is false, params
// are part of the cache key.  If dynamic is true, they aren't, and the
// params buffer is rewritten on every call; since a queue write takes effect
// before any unsubmitted commands, that requires submitting the pending
// commands first, so it is for params that change on every call (like
// Adam's step size).
func (acc *Accelerator) run(k *kernel, g grid, bufs []*buffer, params []uint32, dynamic bool) error {
	if err := k.checkAliasing(bufs); err != nil {
		return err
	}

	// Uniform buffers are padded to a multiple of 16 bytes, as is each
	// kernel's Params struct.
	data := make([]uint32, max(ceilDiv(len(params), 4), 1)*4)
	copy(data, params)

	key := cacheKey(k.label, bufs, data)
	if dynamic {
		key = cacheKey(k.label+" dynamic", bufs, nil)
	}
	e, ok := acc.cache[key]
	if !ok {
		e = &cacheEntry{}
		pkey := cacheKey(k.label, nil, data)
		if p := acc.params[pkey]; p != nil && !dynamic {
			e.shared = p
		} else {
			pb, err := acc.device.CreateBuffer(&wgpu.BufferDescriptor{
				Label: k.label + " params",
				Size:  uint64(len(data)) * 4,
				Usage: wgpu.BufferUsageUniform | wgpu.BufferUsageCopyDst,
			})
			if err != nil {
				return fmt.Errorf("while creating %s params buffer: %w", k.label, err)
			}
			// No command using pb has been recorded yet, so this write
			// needs no flush.
			if err := acc.queue.WriteBuffer(pb, 0, u32Bytes(data)); err != nil {
				pb.Release()
				return fmt.Errorf("while writing %s params buffer: %w", k.label, err)
			}
			if dynamic {
				e.params = pb
			} else {
				e.shared = &sharedParams{buf: pb, key: pkey, in: acc.params}
				acc.params[pkey] = e.shared
			}
		}
		pb := e.params
		if e.shared != nil {
			pb = e.shared.buf
			// Counted now, so that release below lets go of it.
			e.shared.refs++
		}
		bindings := make([]*wgpu.Buffer, 0, len(bufs)+1)
		for _, b := range bufs {
			bindings = append(bindings, b.buf)
		}
		bg, err := k.bindGroup(acc.device, append(bindings, pb)...)
		if err != nil {
			e.release()
			return err
		}
		e.bg = bg
		acc.addCache(key, bufs, e)
	} else if dynamic {
		if err := acc.flush(); err != nil {
			return err
		}
		if err := acc.queue.WriteBuffer(e.params, 0, u32Bytes(data)); err != nil {
			return fmt.Errorf("while writing %s params buffer: %w", k.label, err)
		}
	}

	pass, err := acc.computePass()
	if err != nil {
		return err
	}
	pass.SetPipeline(k.pipeline)
	pass.SetBindGroup(0, e.bg, nil)
	pass.Dispatch(g.x, g.y, g.z)
	// Submit now and then, so that the GPU starts on the commands while more
	// are recorded.
	if acc.dispatches++; acc.dispatches >= maxPendingDispatches {
		return acc.flush()
	}
	return nil
}

// maxPendingDispatches is how many dispatches are recorded before they're
// submitted.
const maxPendingDispatches = 64

// grid is the shape of a dispatch, in workgroups.
type grid struct {
	x, y, z uint32
}

// tiledGrid returns the grid for a kernel that wants wgX x wgY workgroups.
// If wgY exceeds the device's per-dimension limit, the y dimension is folded
// over y and z, possibly overshooting wgY; see "Large grids" in shaders.go.
func (acc *Accelerator) tiledGrid(label string, wgX, wgY int) (grid, error) {
	maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension)
	wgZ := ceilDiv(wgY, maxWG)
	if wgZ > 1 {
		wgY = ceilDiv(wgY, wgZ)
	}
	if wgX > maxWG || wgZ > maxWG {
		return grid{}, fmt.Errorf("%s dispatch of %dx%dx%d workgroups exceeds device limit of %d per dimension", label, wgX, wgY, wgZ, maxWG)
	}
	return grid{uint32(wgX), uint32(wgY), uint32(wgZ)}, nil
}

// elementwiseGrid returns the grid for an elementwise kernel over n
// elements; the kernels grid-stride over anything beyond it.
func elementwiseGrid(n int) grid {
	return grid{uint32(min(ceilDiv(n, elementwiseWorkgroupSize), elementwiseMaxWorkgroups)), 1, 1}
}

// readback maps staging (which must hold at least len(dst) float32s) and
// copies its contents into dst.
func readback(staging *wgpu.Buffer, dst []float32) error {
	size := uint64(len(dst)) * 4
	ctx, cancel := context.WithTimeout(context.Background(), readbackTimeout)
	defer cancel()
	if err := staging.Map(ctx, wgpu.MapModeRead, 0, size); err != nil {
		return fmt.Errorf("while mapping staging buffer: %w", err)
	}
	rng, err := staging.MappedRange(0, size)
	if err != nil {
		_ = staging.Unmap()
		return fmt.Errorf("while getting staging buffer mapped range: %w", err)
	}
	copy(f32Bytes(dst), rng.Bytes())
	if err := staging.Unmap(); err != nil {
		return fmt.Errorf("while unmapping staging buffer: %w", err)
	}
	return nil
}

// kernel is a compiled compute pipeline along with its bind group layout.
// Every kernel uses a single bind group (group 0) whose bindings are numbered
// sequentially from 0.
type kernel struct {
	label    string
	bindings []gputypes.BufferBindingType
	shader   *wgpu.ShaderModule
	bgl      *wgpu.BindGroupLayout
	layout   *wgpu.PipelineLayout
	pipeline *wgpu.ComputePipeline
}

func newKernel(device *wgpu.Device, shader *wgpu.ShaderModuleDescriptor, bindings ...gputypes.BufferBindingType) (_ *kernel, retErr error) {
	label := shader.Label
	k := &kernel{label: label, bindings: bindings}
	defer func() {
		if retErr != nil {
			k.release()
		}
	}()

	var err error
	k.shader, err = device.CreateShaderModule(shader)
	if err != nil {
		return nil, fmt.Errorf("while creating %s shader module: %w", label, err)
	}

	entries := make([]gputypes.BindGroupLayoutEntry, len(bindings))
	for i, t := range bindings {
		entries[i] = gputypes.BindGroupLayoutEntry{
			Binding:    uint32(i),
			Visibility: wgpu.ShaderStageCompute,
			Buffer:     &gputypes.BufferBindingLayout{Type: t},
		}
	}
	k.bgl, err = device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{
		Label:   label,
		Entries: entries,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s bind group layout: %w", label, err)
	}

	k.layout, err = device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            label,
		BindGroupLayouts: []*wgpu.BindGroupLayout{k.bgl},
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s pipeline layout: %w", label, err)
	}

	k.pipeline, err = device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
		Label:      label,
		Layout:     k.layout,
		Module:     k.shader,
		EntryPoint: "main",
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s compute pipeline: %w", label, err)
	}

	return k, nil
}

// checkAliasing verifies that no buffer bound read-write in bufs is also
// bound elsewhere, which WebGPU forbids within a dispatch.
func (k *kernel) checkAliasing(bufs []*buffer) error {
	for i, b := range bufs {
		if k.bindings[i] != gputypes.BufferBindingTypeStorage {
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

// bindGroup binds buffers (in binding order) to the kernel's layout.
func (k *kernel) bindGroup(device *wgpu.Device, buffers ...*wgpu.Buffer) (*wgpu.BindGroup, error) {
	entries := make([]wgpu.BindGroupEntry, len(buffers))
	for i, b := range buffers {
		entries[i] = wgpu.BindGroupEntry{
			Binding: uint32(i),
			Buffer:  b,
			Size:    b.Size(),
		}
	}
	bg, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{
		Label:   k.label,
		Layout:  k.bgl,
		Entries: entries,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s bind group: %w", k.label, err)
	}
	return bg, nil
}

func (k *kernel) release() {
	if k.pipeline != nil {
		k.pipeline.Release()
	}
	if k.layout != nil {
		k.layout.Release()
	}
	if k.bgl != nil {
		k.bgl.Release()
	}
	if k.shader != nil {
		k.shader.Release()
	}
}

// checkBindingSize verifies that a tensor of n float32s fits in a single
// storage buffer binding, and that it can be indexed with u32 in the shaders.
func (acc *Accelerator) checkBindingSize(name string, n int) error {
	if uint64(n)*4 > acc.limits.MaxStorageBufferBindingSize {
		return fmt.Errorf("%s is %d bytes, exceeding device max storage buffer binding size of %d", name, uint64(n)*4, acc.limits.MaxStorageBufferBindingSize)
	}
	if uint64(n)*4 > acc.limits.MaxBufferSize {
		return fmt.Errorf("%s is %d bytes, exceeding device max buffer size of %d", name, uint64(n)*4, acc.limits.MaxBufferSize)
	}
	return acc.checkElementCount(name, n)
}

// checkElementCount verifies that a tensor of n elements can be indexed with
// u32 in the shaders.
func (acc *Accelerator) checkElementCount(name string, n int) error {
	// Leave headroom for the grid-stride loops' i + stride.
	if uint64(n) > math.MaxUint32-elementwiseMaxWorkgroups*elementwiseWorkgroupSize {
		return fmt.Errorf("%s has %d elements, too many to index with u32", name, n)
	}
	return nil
}

func ceilDiv(a, b int) int {
	return (a + b - 1) / b
}

// f32Bytes reinterprets s as bytes.  WebGPU buffers are little-endian, as are
// all platforms we support.
func f32Bytes(s []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*4)
}

// u32View reinterprets float32 storage as the u32 words it holds.
func u32View(s []float32) []uint32 {
	return unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(s))), len(s))
}

func u32Bytes(s []uint32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*4)
}
