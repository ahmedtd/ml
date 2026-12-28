// Package vkops implements tensor operations on the GPU with Vulkan
// directly, without WebGPU.
//
// It runs the same WGSL kernels as wgpuops (see wgpuops.Kernels), compiled
// to SPIR-V by gogpu/naga, and cooperative matrix kernels of its own, SPIR-V
// compiled from GLSL (see coopmat.go), which WebGPU can't express.  Talking
// to Vulkan itself also avoids wgpu's bookkeeping: kernels' bindings
// are pushed (VK_KHR_push_descriptor) rather than kept in bind groups, and
// params and uploads are written to host memory, rather than queued.  See
// package vk for how it calls Vulkan, without cgo.
//
// As in wgpuops, tensors live in device buffers, and operations are recorded
// rather than run immediately (see stream.go); they're submitted when the
// host needs results (Download), or when enough work has been recorded to
// keep the GPU busy.
package vkops

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/vkops/vk"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// Options configures NewAccelerator.
type Options struct {
	// Device selects the device whose name contains it, ignoring case.  ""
	// selects the first discrete GPU, or else the best other device.
	Device string

	// Validation enables Vulkan's validation layer, which must be
	// installed, and prints what it finds.  Setting the environment
	// variable VKOPS_VALIDATION does the same.
	Validation bool

	// Portability allows portability drivers, which implement Vulkan on top
	// of another API and only partly, such as MoltenVK on macOS.  Setting
	// the environment variable VKOPS_PORTABILITY does the same.  They're
	// off by default because the kernels don't all work on them: on MoltenVK
	// 1.4.2, Dense and Attention give wrong results, and there are no
	// cooperative matrices.
	Portability bool
}

// Accelerator holds a Vulkan device, the compute pipelines for each
// supported operation, and the tensors allocated on it.
//
// An Accelerator must be released with Close when no longer needed.  It is
// not safe for concurrent use.
type Accelerator struct {
	dev    *device
	alloc  *allocator
	stream *stream

	// maxWorkgroups is the most workgroups a dispatch may have along each
	// dimension.
	maxWorkgroups int
	// maxBinding is the most bytes a storage buffer binding may have.
	maxBinding uint64

	// kernels holds every kernel, by label.
	kernels map[string]*kernel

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
	lstm                 *kernel

	// denseBig are the variants of wgpuops's dense-big kernel, by format
	// of w.  Dense decodes block-quantized w to BF16 first, or else uses
	// denseQ.
	denseBig weightKernels

	// coop are the bfloat16 kernels, used if bf16 is set.  See SetBF16.
	coop coopKernels
	bf16 bool

	// scores and probs are Attention's working memory.
	scores, probs *buffer

	// readback is the host-visible buffer downloads are copied through,
	// created when first needed.
	readback *vkBuffer

	// nextID numbers buffers, for cache keys.  IDs are never reused.
	nextID uint64

	// tensors holds every live tensor, by buffer ID.
	tensors map[uint64]*gpuTensor

	// scratches holds scratch buffers, by a key naming the operation and
	// buffers they were made for, and idKeys indexes the keys by the buffer
	// IDs they mention, so that freeing a buffer can free the scratch
	// buffers made for it.
	scratches map[string]*scratchEntry
	idKeys    map[uint64][]string
}

// buffer is a device buffer of 32-bit words with a unique ID.
type buffer struct {
	id uint64
	vb *vkBuffer
	n  int // number of 32-bit words: float32s, or packed 16- or 8-bit values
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

// scratchEntry is a cached scratch buffer, and the buffers it is indexed
// under in idKeys.
type scratchEntry struct {
	b   *buffer
	ids []uint64
}

// NewAccelerator opens a Vulkan device, and creates the compute pipelines
// used by the operations in this package.
func NewAccelerator(opts *Options) (_ *Accelerator, retErr error) {
	if opts == nil {
		opts = &Options{}
	}
	dev, err := openDevice(opts)
	if err != nil {
		return nil, err
	}
	acc := &Accelerator{
		dev:       dev,
		alloc:     newAllocator(dev),
		kernels:   map[string]*kernel{},
		tensors:   map[uint64]*gpuTensor{},
		scratches: map[string]*scratchEntry{},
		idKeys:    map[uint64][]string{},
	}
	defer func() {
		if retErr != nil {
			acc.Close()
		}
	}()
	if acc.stream, err = newStream(dev, acc.alloc); err != nil {
		return nil, err
	}
	limits := &dev.props.Limits
	acc.maxWorkgroups = int(min(limits.MaxComputeWorkGroupCount[0], limits.MaxComputeWorkGroupCount[1], limits.MaxComputeWorkGroupCount[2]))
	acc.maxBinding = min(uint64(limits.MaxStorageBufferRange), dev.maxBufferSize)

	var srcs []source
	for _, k := range wgpuops.Kernels() {
		if !k.Coop || dev.coop {
			srcs = append(srcs, source{Kernel: k})
		}
	}
	if dev.coop {
		coop, err := coopSources()
		if err != nil {
			return nil, err
		}
		srcs = append(srcs, coop...)
	}
	code, err := compileAll(dev, srcs)
	if err != nil {
		return nil, err
	}
	ks, err := newKernels(dev, srcs, code)
	for _, k := range ks {
		if k != nil {
			// Close releases them, if there was an error.
			acc.kernels[k.label] = k
		}
	}
	if err != nil {
		return nil, err
	}
	if err := acc.assignKernels(); err != nil {
		return nil, err
	}
	return acc, nil
}

// assignKernels puts the kernels in acc's fields.
func (acc *Accelerator) assignKernels() error {
	var missing []string
	get := func(label string) *kernel {
		k := acc.kernels[label]
		if k == nil {
			missing = append(missing, label)
		}
		return k
	}
	for _, f := range []struct {
		dst   **kernel
		label string
	}{
		{&acc.denseBig.f32, "dense-big"},
		{&acc.denseBig.f16, "dense-big-f16"},
		{&acc.denseBig.bf16, "dense-big-bf16"},
		{&acc.denseBig.f8, "dense-big-f8"},
		{&acc.gemvF32, "gemv"},
		{&acc.gemvF16, "gemv-f16"},
		{&acc.gemvBF16, "gemv-bf16"},
		{&acc.gemvF8, "gemv-f8"},
		{&acc.djdxF16, "djdx-f16"},
		{&acc.embeddingF16, "embedding-f16"},
		{&acc.djdxBF16, "djdx-bf16"},
		{&acc.embeddingBF16, "embedding-bf16"},
		{&acc.djdxF8, "djdx-f8"},
		{&acc.embeddingF8, "embedding-f8"},
		{&acc.djdw, "djdw"},
		{&acc.djdx, "djdx"},
		{&acc.colSumAccumulate, "col-sum-accumulate"},
		{&acc.colSumPartial, "col-sum-partial"},
		{&acc.conv2d, "conv2d"},
		{&acc.conv2dDjdw, "conv2d-djdw"},
		{&acc.conv2dDjdx, "conv2d-djdx"},
		{&acc.add, "add"},
		{&acc.addInto, "add-into"},
		{&acc.copy, "copy"},
		{&acc.relu, "relu"},
		{&acc.reluBackprop, "relu-backprop"},
		{&acc.crossEntropyGrad, "cross-entropy-grad"},
		{&acc.adam, "adam"},
		{&acc.embedding, "embedding"},
		{&acc.embeddingDjdw, "embedding-djdw"},
		{&acc.addBroadcast, "add-broadcast"},
		{&acc.mul, "mul"},
		{&acc.mulAddInto, "mul-add-into"},
		{&acc.colSumProductPartial, "col-sum-product-partial"},
		{&acc.activation, "activation"},
		{&acc.activationBackprop, "activation-backprop"},
		{&acc.matmul, "matmul"},
		{&acc.matmulSmall, "matmul-small"},
		{&acc.permute, "permute"},
		{&acc.softmax, "softmax"},
		{&acc.softmaxBackprop, "softmax-backprop"},
		{&acc.normalize, "normalize"},
		{&acc.normalizeMul, "normalize-mul"},
		{&acc.normalizeBackprop, "normalize-backprop"},
		{&acc.slice, "slice"},
		{&acc.rope, "rope"},
		{&acc.deltaRule, "delta-rule"},
		{&acc.deltaRuleState, "delta-rule-state"},
		{&acc.lstm, "lstm"},
	} {
		*f.dst = get(f.label)
	}
	for _, q := range []struct {
		dst   *quantKernels
		label string
	}{
		{&acc.denseQ, "dense"},
		{&acc.djdxQ, "djdx"},
		{&acc.embeddingQ, "embedding"},
		{&acc.gemvQ, "gemv"},
		{&acc.toBF16Q, "to-bf16"},
		{&acc.toF32Q, "to-f32"},
	} {
		*q.dst = quantKernels{}
		for _, dtype := range wgpuops.QuantDTypes() {
			(*q.dst)[dtype] = get(q.label + "-" + dtype.String())
		}
	}
	if acc.dev.coop {
		for f, name := range denseSPIRV {
			acc.coop.dense[f] = get("coop-" + name)
		}
		acc.coop.matmul = get("coop-matmul")
		acc.coop.matmulTransB = get("coop-matmul-transb")
		acc.coop.softmax = get("softmax-bf16")
		acc.coop.toBF16 = weightKernels{
			f32:   get("f32-to-bf16"),
			f16:   get("f16-to-bf16"),
			f8:    get("f8-to-bf16"),
			quant: acc.toBF16Q,
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("the kernels lack %s", strings.Join(missing, ", "))
	}
	return nil
}

// grown returns the buffers that grow as needed.  See grow.
func (acc *Accelerator) grown() []**buffer {
	o := &acc.coop.operands
	return []**buffer{&o[0], &o[1], &o[2], &acc.scores, &acc.probs, &acc.dequant, &acc.dequant32}
}

// DeviceInfo describes the device the Accelerator is running on.
func (acc *Accelerator) DeviceInfo() DeviceInfo {
	return acc.dev.info
}

// AvailableMemory estimates how many more bytes of GPU memory can be
// allocated, allowing for other programs' use.  ok is false if that's unknown
// (the device lacks VK_EXT_memory_budget).
func (acc *Accelerator) AvailableMemory() (bytes uint64, ok bool) {
	// Memory that's freed once the GPU is done with it counts: wait for
	// that.  (An error is the device's, which the next command reports.)
	if len(acc.stream.garbage) > 0 {
		_ = acc.stream.sync()
	}
	return acc.dev.availableMemory()
}

// Close releases all GPU resources held by the Accelerator, including all of
// its tensors.
func (acc *Accelerator) Close() {
	if acc.dev == nil {
		return
	}
	if acc.stream != nil {
		_ = acc.stream.submit()
		// close waits for the device to go idle, and releases what's
		// pending release.
		acc.stream.close()
		acc.stream = nil
	}
	for _, e := range acc.scratches {
		acc.alloc.destroy(e.b.vb)
	}
	clear(acc.scratches)
	clear(acc.idKeys)
	for id, t := range acc.tensors {
		acc.alloc.destroy(t.b.vb)
		t.b = nil
		delete(acc.tensors, id)
	}
	for _, b := range acc.grown() {
		if *b != nil {
			acc.alloc.destroy((*b).vb)
			*b = nil
		}
	}
	if acc.readback != nil {
		acc.alloc.destroy(acc.readback)
		acc.readback = nil
	}
	for _, k := range acc.kernels {
		k.release(acc.dev.d)
	}
	clear(acc.kernels)
	if acc.alloc != nil && acc.dev.d != nil {
		acc.alloc.close()
	}
	acc.dev.close()
	acc.dev = nil
}

// tensorUsage is the usage of tensors' buffers.
const tensorUsage = vk.BufferUsageStorageBufferBit | vk.BufferUsageTransferSrcBit | vk.BufferUsageTransferDstBit

// newBuffer creates a device buffer of n 32-bit words.  Small and empty
// buffers get at least 16 bytes, since empty buffers can't be bound.
func (acc *Accelerator) newBuffer(label string, n int) (*buffer, error) {
	if err := acc.checkBindingSize(label, n); err != nil {
		return nil, err
	}
	size := uint64(max(n, 4)) * 4
	vb, err := acc.alloc.newVkBuffer(size, tensorUsage, memDevice)
	if errors.Is(err, errOutOfMemory) && (len(acc.stream.garbage) > 0 || acc.stream.cur != nil) {
		// Buffers freed while the GPU may still use them are released once
		// it's done with them, which may be about to happen: wait for it,
		// and try again.
		if err := acc.stream.sync(); err != nil {
			return nil, err
		}
		vb, err = acc.alloc.newVkBuffer(size, tensorUsage, memDevice)
	}
	if err != nil {
		return nil, fmt.Errorf("while creating %s buffer: %w", label, err)
	}
	acc.nextID++
	return &buffer{id: acc.nextID, vb: vb, n: n}, nil
}

// release frees b once the commands recorded so far are done with it.
func (acc *Accelerator) release(b *buffer) {
	vb := b.vb
	acc.stream.defer_(func() { acc.alloc.destroy(vb) })
}

// allocTensor allocates a zero-filled tensor of n words.
func (acc *Accelerator) allocTensor(label string, n int, dtype tensor.DType, shape []int) (tensor.Tensor, error) {
	b, err := acc.newBuffer(label, n)
	if err != nil {
		return nil, err
	}
	if err := acc.clearBuffer(b); err != nil {
		acc.release(b)
		return nil, err
	}
	t := &gpuTensor{acc: acc, shape: slices.Clone(shape), dtype: dtype, b: b}
	acc.tensors[b.id] = t
	return t, nil
}

// Alloc allocates a zero-filled tensor.
func (acc *Accelerator) Alloc(shape ...int) (tensor.Tensor, error) {
	if err := tensor.CheckValidShape(shape); err != nil {
		return nil, err
	}
	return acc.allocTensor("tensor", tensor.Size(shape), tensor.F32, shape)
}

// Free releases t's buffer.  Unlike wgpuops's, it doesn't wait for the GPU:
// the buffer is released once the operations recorded so far are done.
func (acc *Accelerator) Free(t tensor.Tensor) {
	gt, ok := t.(*gpuTensor)
	if !ok || gt == nil || gt.acc != acc || gt.b == nil {
		return
	}
	acc.evict(gt.b.id)
	acc.release(gt.b)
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
		return nil, fmt.Errorf("%s (%T) was not allocated by a vkops.Accelerator", name, t)
	}
	if gt.acc != acc {
		return nil, fmt.Errorf("%s was allocated by a different vkops.Accelerator", name)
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

// sync submits the pending commands and waits for them to finish.
func (acc *Accelerator) sync() error {
	return acc.stream.sync()
}

// cacheKey names an operation's scratch memory: the kernel (or other
// label), the buffers it binds, and its params.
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

// evict releases the scratch buffers made for buffer id, and, through them,
// those made for them.
func (acc *Accelerator) evict(id uint64) {
	keys := acc.idKeys[id]
	delete(acc.idKeys, id)
	for _, key := range keys {
		e, ok := acc.scratches[key]
		if !ok {
			continue
		}
		delete(acc.scratches, key)
		for _, other := range e.ids {
			if other == id {
				continue
			}
			acc.idKeys[other] = slices.DeleteFunc(acc.idKeys[other], func(k string) bool { return k == key })
			if len(acc.idKeys[other]) == 0 {
				delete(acc.idKeys, other)
			}
		}
		acc.evict(e.b.id)
		acc.release(e.b)
	}
}

// scratch returns a scratch buffer of n words, cached under key (which
// should name the operation and buffers it is for, as from cacheKey) and
// released along with any of refs.
func (acc *Accelerator) scratch(key string, refs []*buffer, n int) (*buffer, error) {
	key = "scratch " + key
	if e, ok := acc.scratches[key]; ok {
		return e.b, nil
	}
	b, err := acc.newBuffer(key, n)
	if err != nil {
		return nil, err
	}
	e := &scratchEntry{b: b}
	acc.scratches[key] = e
	for _, r := range refs {
		if !slices.Contains(e.ids, r.id) {
			e.ids = append(e.ids, r.id)
			acc.idKeys[r.id] = append(acc.idKeys[r.id], key)
		}
	}
	return b, nil
}

// run records a dispatch of k over grid g, with bufs bound in order and then
// a uniform buffer holding params.  dynamic is for wgpuops's callers'
// sake: params are written to the batch's memory, so whether they change
// from call to call doesn't matter.
func (acc *Accelerator) run(k *kernel, g grid, bufs []*buffer, params []uint32, dynamic bool) error {
	_ = dynamic
	if err := k.checkAliasing(bufs); err != nil {
		return err
	}
	if len(bufs)+1 != len(k.bindings) {
		return fmt.Errorf("%s: %d buffers for %d bindings", k.label, len(bufs), len(k.bindings))
	}
	s := acc.stream
	b, err := s.batch()
	if err != nil {
		return err
	}

	// Uniform buffers are padded to a multiple of 16 bytes, as is each
	// kernel's Params struct.
	size := uint64(max(ceilDiv(len(params), 4), 1)) * 16
	ub, off, err := s.hostMemory(b, false, size, s.uniformAlign)
	if err != nil {
		return err
	}
	dst := ub.bytes()[off : off+size]
	clear(dst)
	copy(dst, u32Bytes(params))

	infos := make([]vk.DescriptorBufferInfo, len(k.bindings))
	writes := make([]vk.WriteDescriptorSet, len(k.bindings))
	var reads, written []vk.Buffer
	for i, buf := range bufs {
		infos[i] = vk.DescriptorBufferInfo{Buffer: buf.vb.buf, Range: vk.WholeSize}
		if k.bindings[i] == wgpuops.ReadWrite {
			written = append(written, buf.vb.buf)
		} else {
			reads = append(reads, buf.vb.buf)
		}
	}
	infos[len(bufs)] = vk.DescriptorBufferInfo{Buffer: ub.buf, Offset: vk.DeviceSize(off), Range: vk.DeviceSize(size)}
	for i := range writes {
		writes[i] = vk.WriteDescriptorSet{
			SType:           vk.StructureTypeWriteDescriptorSet,
			DstBinding:      uint32(i),
			DescriptorCount: 1,
			DescriptorType:  descriptorType(k.bindings[i]),
			PBufferInfo:     &infos[i],
		}
	}

	s.access(b, reads, written)
	d := acc.dev.d
	if b.pipeline != k.pipeline {
		d.CmdBindComputePipeline(b.cb, k.pipeline)
		b.pipeline = k.pipeline
	}
	d.CmdPushDescriptorSet(b.cb, k.layout, 0, writes)
	d.CmdDispatch(b.cb, g.x, g.y, g.z)
	// Submit now and then, so that the GPU starts on the commands while more
	// are recorded.
	if b.dispatches++; b.dispatches >= maxPendingDispatches {
		return s.submit()
	}
	return nil
}

// grid is the shape of a dispatch, in workgroups.
type grid struct {
	x, y, z uint32
}

// tiledGrid returns the grid for a kernel that wants wgX x wgY workgroups.
// If wgY exceeds the device's per-dimension limit, the y dimension is folded
// over y and z, possibly overshooting wgY; see "Large grids" in wgpuops's
// shaders.go.
func (acc *Accelerator) tiledGrid(label string, wgX, wgY int) (grid, error) {
	maxWG := acc.maxWorkgroups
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
	return grid{uint32(min(ceilDiv(n, wgpuops.ElementwiseWorkgroupSize), wgpuops.ElementwiseMaxWorkgroups)), 1, 1}
}

// checkBindingSize verifies that a tensor of n words fits in a single
// storage buffer binding, and that it can be indexed with u32 in the shaders.
func (acc *Accelerator) checkBindingSize(name string, n int) error {
	if uint64(n)*4 > acc.maxBinding {
		return fmt.Errorf("%s is %d bytes, exceeding the device's max storage buffer binding size of %d", name, uint64(n)*4, acc.maxBinding)
	}
	return acc.checkElementCount(name, n)
}

// checkElementCount verifies that a tensor of n elements can be indexed with
// u32 in the shaders.
func (acc *Accelerator) checkElementCount(name string, n int) error {
	// Leave headroom for the grid-stride loops' i + stride.
	if uint64(n) > math.MaxUint32-wgpuops.ElementwiseMaxWorkgroups*wgpuops.ElementwiseWorkgroupSize {
		return fmt.Errorf("%s has %d elements, too many to index with u32", name, n)
	}
	return nil
}

func ceilDiv(a, b int) int {
	return (a + b - 1) / b
}

// f32Bytes reinterprets s as bytes.  Vulkan buffers are little-endian here,
// as are all platforms we support.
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
