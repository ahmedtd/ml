package vkops

import (
	"fmt"
	"time"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/vkops/vk"
)

// Commands are recorded into a batch, a command buffer that is submitted
// when the host needs results, or when it holds enough work to keep the GPU
// busy.  Each submission signals the next value of a timeline semaphore, so
// that the host can tell which batches have finished, and recycle their
// command buffers and memory, and free what they used.
//
// Each batch has its own host-visible memory for kernels' params (uniform
// buffers, pushed as descriptors) and for uploads (staging buffers, copied
// to their destinations in the batch), which it writes as it records.  The
// memory is recycled once the batch has finished.  So neither params nor
// uploads need a submission or a wait, and they take effect in the order
// they're recorded.
//
// Within a batch, a global memory barrier separates a command from any
// earlier one it depends on: one that wrote a buffer it reads or writes, or
// that read a buffer it writes.  Each batch starts with a barrier, which
// orders it after the batches before it.

// waitTimeout bounds how long we wait for the GPU.
const waitTimeout = 30 * time.Second

const (
	// maxPendingDispatches is how many dispatches a batch records before
	// it's submitted.
	maxPendingDispatches = 64

	// uniformChunkSize is the size of the buffers params are written to.
	uniformChunkSize = 64 << 10

	// stagingChunkSize is the size of the staging buffers uploads are
	// written to.  A batch is submitted once it has used maxBatchStaging
	// bytes of them, and an upload waits for earlier ones to finish once
	// maxStaging bytes are in use.
	stagingChunkSize = 64 << 20
	maxBatchStaging  = 4 * stagingChunkSize
	maxStaging       = 16 * stagingChunkSize
)

// hostChunk is a host-visible buffer that a batch writes into, front to back.
type hostChunk struct {
	b    *vkBuffer
	used uint64
}

// batch is a command buffer being recorded or executed, and what it uses.
type batch struct {
	cb vk.CommandBuffer
	// value is the timeline value its submission signals.
	value uint64

	uniforms []*hostChunk
	staging  []*hostChunk

	dispatches   int
	stagingBytes uint64
	// pipeline is the pipeline last bound, or 0.
	pipeline vk.Pipeline
}

// garbage is something to release once the timeline reaches value.
type garbage struct {
	value   uint64
	release func()
}

// stream records and submits batches.
type stream struct {
	dev   *device
	alloc *allocator

	pool vk.CommandPool
	sem  vk.Semaphore

	// next is the timeline value the next batch signals; completed is the
	// latest value known to be reached.
	next, completed uint64

	cur      *batch
	inflight []*batch
	idle     []*batch

	freeUniforms, freeStaging []*hostChunk
	// stagingInUse is the bytes of staging chunks in batches recorded or
	// in flight.
	stagingInUse uint64

	garbage []garbage

	// written and read are the buffers written and read since the last
	// barrier.
	written, read map[vk.Buffer]bool

	uniformAlign uint64
}

func newStream(dev *device, alloc *allocator) (*stream, error) {
	s := &stream{
		dev:          dev,
		alloc:        alloc,
		next:         1,
		written:      map[vk.Buffer]bool{},
		read:         map[vk.Buffer]bool{},
		uniformAlign: max(uint64(dev.props.Limits.MinUniformBufferOffsetAlignment), 16),
	}
	var err error
	s.pool, err = dev.d.CreateCommandPool(&vk.CommandPoolCreateInfo{
		SType:            vk.StructureTypeCommandPoolCreateInfo,
		Flags:            vk.CommandPoolCreateResetCommandBufferBit,
		QueueFamilyIndex: dev.family,
	})
	if err != nil {
		return nil, err
	}
	s.sem, err = dev.d.CreateTimelineSemaphore(0)
	if err != nil {
		dev.d.DestroyCommandPool(s.pool)
		return nil, err
	}
	return s, nil
}

// close waits for the device, and releases everything.
func (s *stream) close() {
	if s.cur != nil {
		_ = s.dev.d.EndCommandBuffer(s.cur.cb)
		s.recycle(s.cur)
		s.cur = nil
	}
	_ = s.dev.d.DeviceWaitIdle()
	s.completed = s.next - 1
	s.collect()
	for _, c := range append(s.freeUniforms, s.freeStaging...) {
		s.alloc.destroy(c.b)
	}
	s.freeUniforms, s.freeStaging = nil, nil
	s.dev.d.DestroyCommandPool(s.pool)
	s.dev.d.DestroySemaphore(s.sem)
}

// batch returns the batch being recorded, beginning one if needed.
func (s *stream) batch() (*batch, error) {
	if s.cur != nil {
		return s.cur, nil
	}
	var b *batch
	if n := len(s.idle); n > 0 {
		b, s.idle = s.idle[n-1], s.idle[:n-1]
	} else {
		cb, err := s.dev.d.AllocateCommandBuffer(s.pool)
		if err != nil {
			return nil, err
		}
		b = &batch{cb: cb}
	}
	if err := s.dev.d.BeginCommandBuffer(b.cb); err != nil {
		s.idle = append(s.idle, b)
		return nil, err
	}
	b.value = s.next
	s.cur = b
	// Order this batch after the ones before it.
	s.barrier(b)
	return b, nil
}

// barrier records a full barrier between commands.
//
// A barrier between the compute and transfer stages, of their shader and
// transfer accesses, would be enough by Vulkan's rules, and the validation
// layer's synchronization checks agree.  But on NVIDIA's driver (595.112,
// RTX 5080) a kernel's writes then sometimes lose to an earlier copy's to
// the same buffer: TestTransferOrdering fails about 7 runs in 8.  It never
// does with every stage and every memory access, nor with either alone.
// (wgpuops works around what's probably the same bug in wgpu; see its
// transfer.go.)  On a GPU, a barrier between kernels drains the pipeline
// either way, so the wider one costs about the same.
func (s *stream) barrier(b *batch) {
	stages := vk.PipelineStageAllCommandsBit
	s.dev.d.CmdMemoryBarrier(b.cb, stages, stages, &vk.MemoryBarrier{
		SType:         vk.StructureTypeMemoryBarrier,
		SrcAccessMask: vk.AccessMemoryWriteBit,
		DstAccessMask: vk.AccessMemoryReadBit | vk.AccessMemoryWriteBit,
	})
	clear(s.written)
	clear(s.read)
}

// access records that the next command reads and writes the given buffers,
// first recording a barrier if it depends on an earlier one.
func (s *stream) access(b *batch, reads, writes []vk.Buffer) {
	hazard := false
	for _, r := range reads {
		hazard = hazard || s.written[r]
	}
	for _, w := range writes {
		hazard = hazard || s.written[w] || s.read[w]
	}
	if hazard {
		s.barrier(b)
	}
	for _, r := range reads {
		s.read[r] = true
	}
	for _, w := range writes {
		s.written[w] = true
	}
}

// hostMemory returns n bytes of the batch's host-visible memory of the given
// kind (uniforms or staging), aligned to align, as a buffer and offset.
func (s *stream) hostMemory(b *batch, staging bool, n, align uint64) (*vkBuffer, uint64, error) {
	chunks, free, size := &b.uniforms, &s.freeUniforms, uint64(uniformChunkSize)
	usage := vk.BufferUsageUniformBufferBit
	if staging {
		chunks, free, size = &b.staging, &s.freeStaging, stagingChunkSize
		usage = vk.BufferUsageTransferSrcBit
	}
	if n > size {
		return nil, 0, fmt.Errorf("can't stage %d bytes in chunks of %d", n, size)
	}
	if k := len(*chunks); k > 0 {
		c := (*chunks)[k-1]
		off := (c.used + align - 1) / align * align
		if off+n <= size {
			c.used = off + n
			return c.b, off, nil
		}
	}
	var c *hostChunk
	if k := len(*free); k > 0 {
		c, *free = (*free)[k-1], (*free)[:k-1]
		c.used = 0
	} else {
		vb, err := s.alloc.newVkBuffer(size, usage, memUpload)
		if err != nil {
			return nil, 0, err
		}
		c = &hostChunk{b: vb}
	}
	if staging {
		s.stagingInUse += size
		b.stagingBytes += size
	}
	*chunks = append(*chunks, c)
	c.used = n
	return c.b, 0, nil
}

// submit submits the batch being recorded, if any, without waiting for it.
func (s *stream) submit() error {
	b := s.cur
	if b == nil {
		return nil
	}
	s.cur = nil
	if err := s.dev.d.EndCommandBuffer(b.cb); err != nil {
		s.recycle(b)
		return err
	}
	value := b.value
	timeline := &vk.TimelineSemaphoreSubmitInfo{
		SType:                     vk.StructureTypeTimelineSemaphoreSubmitInfo,
		SignalSemaphoreValueCount: 1,
		PSignalSemaphoreValues:    &value,
	}
	sem := s.sem
	cb := b.cb
	err := s.dev.d.QueueSubmit(s.dev.queue, []vk.SubmitInfo{{
		SType:                vk.StructureTypeSubmitInfo,
		PNext:                unsafe.Pointer(timeline),
		CommandBufferCount:   1,
		PCommandBuffers:      &cb,
		SignalSemaphoreCount: 1,
		PSignalSemaphores:    &sem,
	}}, 0)
	if err != nil {
		s.recycle(b)
		return fmt.Errorf("while submitting commands: %w", err)
	}
	s.next++
	s.inflight = append(s.inflight, b)
	return nil
}

// recycle returns a batch that has finished (or was never submitted) to the
// idle list, and its memory to the free lists.
func (s *stream) recycle(b *batch) {
	_ = s.dev.d.ResetCommandBuffer(b.cb)
	s.freeUniforms = append(s.freeUniforms, b.uniforms...)
	s.freeStaging = append(s.freeStaging, b.staging...)
	s.stagingInUse -= b.stagingBytes
	b.uniforms, b.staging = b.uniforms[:0], b.staging[:0]
	b.dispatches, b.stagingBytes, b.pipeline = 0, 0, 0
	s.idle = append(s.idle, b)
}

// poll updates completed, and recycles and collects what it can.
func (s *stream) poll() error {
	v, err := s.dev.d.GetSemaphoreCounterValue(s.sem)
	if err != nil {
		return err
	}
	s.completed = max(s.completed, v)
	s.collect()
	return nil
}

// wait waits for the timeline to reach value.
func (s *stream) wait(value uint64) error {
	if value <= s.completed {
		return nil
	}
	switch r := s.dev.d.WaitSemaphore(s.sem, value, uint64(waitTimeout)); r {
	case vk.Success:
	case vk.Timeout:
		return fmt.Errorf("timed out after %v waiting for the GPU", waitTimeout)
	default:
		return fmt.Errorf("while waiting for the GPU: %w", r.Check("vkWaitSemaphores"))
	}
	s.completed = max(s.completed, value)
	s.collect()
	return nil
}

// sync submits the batch being recorded, and waits for everything to
// finish.
func (s *stream) sync() error {
	if err := s.submit(); err != nil {
		return err
	}
	return s.wait(s.next - 1)
}

// collect recycles the batches, and releases the garbage, that the timeline
// has passed.
func (s *stream) collect() {
	n := 0
	for _, b := range s.inflight {
		if b.value > s.completed {
			break
		}
		s.recycle(b)
		n++
	}
	s.inflight = s.inflight[n:]
	n = 0
	for _, g := range s.garbage {
		if g.value > s.completed {
			break
		}
		g.release()
		n++
	}
	s.garbage = s.garbage[n:]
}

// defer_ releases something once the commands recorded so far have finished.
func (s *stream) defer_(release func()) {
	value := s.next - 1
	if s.cur != nil {
		value = s.cur.value
	}
	if s.cur == nil && value > s.completed {
		// The submitted work may be done already: a model closed after its
		// last results were read shouldn't hold its memory until there's
		// more work.  (With a batch being recorded, the release waits for
		// that batch anyway.  An error here is the device's, which the next
		// command reports.)
		_ = s.poll()
	}
	if value <= s.completed {
		release()
		return
	}
	s.garbage = append(s.garbage, garbage{value, release})
}

// stage returns room for n bytes of upload data, in the batch being
// recorded, after waiting for earlier uploads if too much staging memory is
// in use.
func (s *stream) stage(n uint64) (*batch, *vkBuffer, uint64, error) {
	if s.cur != nil && s.cur.stagingBytes >= maxBatchStaging {
		if err := s.submit(); err != nil {
			return nil, nil, 0, err
		}
	}
	for s.stagingInUse+stagingChunkSize > maxStaging && len(s.inflight) > 0 {
		if err := s.wait(s.inflight[0].value); err != nil {
			return nil, nil, 0, err
		}
	}
	b, err := s.batch()
	if err != nil {
		return nil, nil, 0, err
	}
	buf, off, err := s.hostMemory(b, true, n, 16)
	if err != nil {
		return nil, nil, 0, err
	}
	return b, buf, off, nil
}
