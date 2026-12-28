//go:build darwin && arm64

// Package mtlops implements tensor operations on Apple GPUs with Metal
// directly, without WebGPU.
//
// Like vkops, it runs the same WGSL kernels as wgpuops (see wgpuops.Kernels),
// translated to MSL by gogpu/naga, and kernels of its own, written in MSL,
// that WebGPU can't express: products on Metal 4's tensor ops, which run on
// M5's neural accelerators (see tensorops.go).  Its host code for the
// operations is vkops's (ops.go, transformer.go and weights.go are copies).
// See package mtl for how it calls Metal, without cgo.
//
// Tensors live in buffers in memory the host and GPU share, which the host
// reads and writes directly when the GPU isn't using them (see transfer.go).
// Operations are recorded rather than run immediately (see stream.go); they're
// submitted when the host needs results (Download), or when enough work has
// been recorded to keep the GPU busy.
package mtlops

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/mtlops/mtl"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// ErrNoDevice is returned by NewAccelerator if there's no Metal device.
var ErrNoDevice = errors.New("no Metal device available")

// Options configures NewAccelerator.
type Options struct {
	// NoTensorOps leaves out the Metal 4 tensor-op kernels, as if the
	// device couldn't run them.
	NoTensorOps bool
}

// DeviceInfo describes a Metal device.
type DeviceInfo struct {
	Name string
	// TensorOps is whether the products' bfloat16 kernels, on Metal 4's
	// tensor ops, run on it.  See SetBF16.
	TensorOps bool
	// NeuralAccelerators is whether its GPU cores have neural accelerators
	// (M5 and later: GPU family Apple10), which run the tensor ops.
	NeuralAccelerators bool
}

// device is the Metal device, and what we know of it.
type device struct {
	mtl.Device
	info DeviceInfo
	// coop is whether the tensor-op kernels are used.
	coop bool
}

// maxWorkgroups is the most threadgroups a dispatch has along each
// dimension: WebGPU's limit, which the WGSL kernels are written for.
const maxWorkgroups = 65535

// Accelerator holds a Metal device, the compute pipelines for each
// supported operation, and the tensors allocated on it.
//
// An Accelerator must be released with Close when no longer needed.  It is
// not safe for concurrent use.
type Accelerator struct {
	dev    *device
	stream *stream

	// maxWorkgroups is the most workgroups a dispatch may have along each
	// dimension.
	maxWorkgroups int
	// maxBinding is the most bytes a buffer may have.
	maxBinding uint64

	// kernels holds every kernel, by label.
	kernels map[string]*kernel

	// fill and copy are the transfer kernels.  See transfer.go.
	fill struct{ fill, copy *kernel }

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
	// the tensor-op kernels' operands.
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

	// coop are the bfloat16 tensor-op kernels, used if bf16 is set.  See
	// SetBF16.
	coop coopKernels
	bf16 bool

	// scores and probs are Attention's working memory.
	scores, probs *buffer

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

// buffer is a buffer of 32-bit words with a unique ID.
type buffer struct {
	id uint64
	mb mtl.Buffer
	n  int // number of 32-bit words: float32s, or packed 16- or 8-bit values
	// lastUse is the seq of the last batch to use it.  See stream.
	lastUse uint64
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

// NewAccelerator opens the Metal device, and creates the compute pipelines
// used by the operations in this package.
func NewAccelerator(opts *Options) (_ *Accelerator, retErr error) {
	if opts == nil {
		opts = &Options{}
	}
	md, err := mtl.CreateSystemDefaultDevice()
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrNoDevice, err)
	}
	dev := &device{Device: md}
	dev.info = DeviceInfo{
		Name:               md.Name(),
		NeuralAccelerators: md.SupportsFamily(mtl.GPUFamilyApple10),
	}
	dev.coop = !opts.NoTensorOps && md.SupportsFamily(mtl.GPUFamilyMetal4)
	acc := &Accelerator{
		dev:           dev,
		maxWorkgroups: maxWorkgroups,
		maxBinding:    md.MaxBufferLength(),
		kernels:       map[string]*kernel{},
		tensors:       map[uint64]*gpuTensor{},
		scratches:     map[string]*scratchEntry{},
		idKeys:        map[uint64][]string{},
	}
	defer func() {
		if retErr != nil {
			acc.Close()
		}
	}()
	if acc.stream, err = newStream(md); err != nil {
		return nil, err
	}

	srcs := transferSources()
	for _, k := range wgpuops.Kernels() {
		if !k.Coop || dev.coop {
			srcs = append(srcs, source{Kernel: k})
		}
	}
	if dev.coop {
		coop := coopSources(dev)
		if len(coop) == 0 {
			dev.coop = false
		}
		srcs = append(srcs, coop...)
	}
	ks, err := newKernels(md, srcs)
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
	dev.info.TensorOps = dev.coop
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
		{&acc.fill.fill, "mtl-fill"},
		{&acc.fill.copy, "mtl-copy"},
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
		for f, name := range denseNames {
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
// allocated before performance suffers: the device's recommended working
// set, less what it has allocated.
func (acc *Accelerator) AvailableMemory() (bytes uint64, ok bool) {
	// Memory that's freed once the GPU is done with it counts: wait for
	// that.  (An error is the device's, which the next command reports.)
	if acc.stream.cur != nil || len(acc.stream.inFlight) > 0 {
		_ = acc.stream.sync()
	}
	limit, used := acc.dev.RecommendedMaxWorkingSetSize(), acc.dev.CurrentAllocatedSize()
	if used >= limit {
		return 0, true
	}
	return limit - used, true
}

// Close releases all GPU resources held by the Accelerator, including all of
// its tensors.
func (acc *Accelerator) Close() {
	if acc.dev == nil {
		return
	}
	if acc.stream != nil {
		acc.stream.close()
		acc.stream = nil
	}
	for _, e := range acc.scratches {
		e.b.mb.Release()
	}
	clear(acc.scratches)
	clear(acc.idKeys)
	for id, t := range acc.tensors {
		t.b.mb.Release()
		t.b = nil
		delete(acc.tensors, id)
	}
	for _, b := range acc.grown() {
		if *b != nil {
			(*b).mb.Release()
			*b = nil
		}
	}
	for _, k := range acc.kernels {
		k.release()
	}
	clear(acc.kernels)
	acc.dev.Release()
	acc.dev = nil
}

// newBuffer creates a zero-filled buffer of n 32-bit words.  Small and empty
// buffers get at least 16 bytes.
func (acc *Accelerator) newBuffer(label string, n int) (*buffer, error) {
	if err := acc.checkBindingSize(label, n); err != nil {
		return nil, err
	}
	size := uint64(max(n, 4)) * 4
	mb, err := acc.dev.NewBuffer(size)
	if err != nil && (acc.stream.cur != nil || len(acc.stream.inFlight) > 0) {
		// Buffers freed while the GPU may still use them are released once
		// it's done with them, which may be about to happen: wait for it,
		// and try again.
		if err := acc.stream.sync(); err != nil {
			return nil, err
		}
		mb, err = acc.dev.NewBuffer(size)
	}
	if err != nil {
		return nil, fmt.Errorf("while creating %s buffer: %w", label, err)
	}
	acc.nextID++
	return &buffer{id: acc.nextID, mb: mb, n: n}, nil
}

// release frees b once the commands recorded so far are done with it.
func (acc *Accelerator) release(b *buffer) {
	if acc.idle(b) {
		b.mb.Release()
		return
	}
	acc.stream.defer_(b.mb.Release)
}

// allocTensor allocates a zero-filled tensor of n words.  (New buffers are
// zero-filled.)
func (acc *Accelerator) allocTensor(label string, n int, dtype tensor.DType, shape []int) (tensor.Tensor, error) {
	b, err := acc.newBuffer(label, n)
	if err != nil {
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

// Free releases t's buffer.  It doesn't wait for the GPU: the buffer is
// released once the operations recorded so far are done.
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
		return nil, fmt.Errorf("%s (%T) was not allocated by a mtlops.Accelerator", name, t)
	}
	if gt.acc != acc {
		return nil, fmt.Errorf("%s was allocated by a different mtlops.Accelerator", name)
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
// the params (bound as bytes).  dynamic is for wgpuops's callers' sake:
// params are copied into the command buffer, so whether they change from
// call to call doesn't matter.
func (acc *Accelerator) run(k *kernel, g grid, bufs []*buffer, params []uint32, dynamic bool) error {
	_ = dynamic
	if err := k.checkAliasing(bufs); err != nil {
		return err
	}
	if len(bufs)+1 != len(k.bindings) {
		return fmt.Errorf("%s: %d buffers for %d bindings", k.label, len(bufs), len(k.bindings))
	}
	if g.x == 0 || g.y == 0 || g.z == 0 {
		return nil
	}
	s := acc.stream
	b, err := s.batch()
	if err != nil {
		return err
	}
	enc := b.enc
	if b.pipeline != k {
		enc.SetPipeline(k.pipeline)
		b.pipeline = k
	}
	for i, buf := range bufs {
		enc.SetBuffer(buf.mb, 0, uint64(i))
		buf.lastUse = b.seq
	}
	// Params structs are padded to a multiple of 16 bytes, as uniform
	// buffers are.
	var pbuf [64]uint32
	words := max(ceilDiv(len(params), 4), 1) * 4
	var p []uint32
	if words <= len(pbuf) {
		p = pbuf[:words]
	} else {
		p = make([]uint32, words)
	}
	copy(p, params)
	enc.SetBytes(u32Bytes(p), uint64(len(bufs)))
	if k.sizes != nil {
		var sbuf [16]uint32
		sizes := sbuf[:max(ceilDiv(len(k.sizes), 4), 1)*4]
		for i, bi := range k.sizes {
			sizes[i] = uint32(min(bufs[bi].mb.Len(), math.MaxUint32))
		}
		enc.SetBytes(u32Bytes(sizes), uint64(len(k.bindings)))
	}
	enc.Dispatch(mtl.Size{Width: uint64(g.x), Height: uint64(g.y), Depth: uint64(g.z)}, k.threads)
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
// If wgY exceeds the per-dimension limit, the y dimension is folded over y
// and z, possibly overshooting wgY; see "Large grids" in wgpuops's
// shaders.go.
func (acc *Accelerator) tiledGrid(label string, wgX, wgY int) (grid, error) {
	maxWG := acc.maxWorkgroups
	wgZ := ceilDiv(wgY, maxWG)
	if wgZ > 1 {
		wgY = ceilDiv(wgY, wgZ)
	}
	if wgX > maxWG || wgZ > maxWG {
		return grid{}, fmt.Errorf("%s dispatch of %dx%dx%d workgroups exceeds the limit of %d per dimension", label, wgX, wgY, wgZ, maxWG)
	}
	return grid{uint32(wgX), uint32(wgY), uint32(wgZ)}, nil
}

// elementwiseGrid returns the grid for an elementwise kernel over n
// elements; the kernels grid-stride over anything beyond it.
func elementwiseGrid(n int) grid {
	return grid{uint32(min(ceilDiv(n, wgpuops.ElementwiseWorkgroupSize), wgpuops.ElementwiseMaxWorkgroups)), 1, 1}
}

// checkBindingSize verifies that a tensor of n words fits in a buffer, and
// that it can be indexed with u32 in the shaders.
func (acc *Accelerator) checkBindingSize(name string, n int) error {
	if uint64(n)*4 > acc.maxBinding {
		return fmt.Errorf("%s is %d bytes, exceeding the device's max buffer size of %d", name, uint64(n)*4, acc.maxBinding)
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

// f32Bytes reinterprets s as bytes.  Buffers are little-endian, as is
// Apple silicon.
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
