// Package wgpuops implements tensor operations on the GPU using WebGPU
// (github.com/gogpu/wgpu).
//
// The current implementations are "eager": every call uploads its inputs to
// freshly-allocated GPU buffers, runs the kernel(s), and immediately reads the
// results back to the CPU.
package wgpuops

import (
	"context"
	"fmt"
	"math"
	"slices"
	"time"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// readbackTimeout bounds how long we wait for the GPU to finish and the
// staging buffer to become mappable.
const readbackTimeout = 30 * time.Second

// Accelerator holds an initialized WebGPU device and queue, plus the compiled
// compute pipelines for each supported operation.
//
// An Accelerator must be released with Close when no longer needed.
type Accelerator struct {
	instance *wgpu.Instance
	adapter  *wgpu.Adapter
	device   *wgpu.Device
	queue    *wgpu.Queue
	limits   gputypes.Limits

	dense *kernel
	relu  *kernel
}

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

	acc := &Accelerator{}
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
		return nil, fmt.Errorf("while requesting wgpu adapter: %w", err)
	}
	acc.device, err = acc.adapter.RequestDevice(nil)
	if err != nil {
		return nil, fmt.Errorf("while requesting wgpu device: %w", err)
	}
	acc.queue = acc.device.Queue()
	acc.limits = acc.device.Limits()

	ro := gputypes.BufferBindingTypeReadOnlyStorage
	rw := gputypes.BufferBindingTypeStorage
	uni := gputypes.BufferBindingTypeUniform

	acc.dense, err = newKernel(acc.device, "dense", denseWGSL, ro, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.relu, err = newKernel(acc.device, "relu", reluWGSL, rw, uni)
	if err != nil {
		return nil, err
	}

	return acc, nil
}

// AdapterInfo describes the adapter the Accelerator is running on.
func (acc *Accelerator) AdapterInfo() gputypes.AdapterInfo {
	return acc.adapter.Info()
}

// Close releases all GPU resources held by the Accelerator.
func (acc *Accelerator) Close() {
	for _, k := range []*kernel{acc.relu, acc.dense} {
		if k != nil {
			k.release()
		}
	}
	acc.relu, acc.dense = nil, nil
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

// Dense computes the linear part of a dense layer, a = x * transpose(w) + b:
//
//	a[k, i] = sum_j w[i, j] * x[k, j] + b[i]
//
// Shapes follow toolbox.Layer.Apply:
//   - w: (OutputSize, InputSize)
//   - x: (BatchSize, InputSize)
//   - b: (OutputSize)
//   - a: (BatchSize, OutputSize)
func (acc *Accelerator) Dense(w, x, b, a *toolbox.AF32) error {
	if len(w.Shape) != 2 {
		return fmt.Errorf("w must be rank 2, got shape %v", w.Shape)
	}
	if len(x.Shape) != 2 {
		return fmt.Errorf("x must be rank 2, got shape %v", x.Shape)
	}
	outputSize, inputSize := w.Shape[0], w.Shape[1]
	batchSize := x.Shape[0]
	if x.Shape[1] != inputSize {
		return fmt.Errorf("x shape %v incompatible with w shape %v", x.Shape, w.Shape)
	}
	if !slices.Equal(b.Shape, []int{outputSize}) {
		return fmt.Errorf("b shape %v, want [%d]", b.Shape, outputSize)
	}
	if !slices.Equal(a.Shape, []int{batchSize, outputSize}) {
		return fmt.Errorf("a shape %v, want [%d %d]", a.Shape, batchSize, outputSize)
	}
	for name, t := range map[string]*toolbox.AF32{"w": w, "x": x, "b": b, "a": a} {
		if err := checkAF32(name, t); err != nil {
			return err
		}
	}
	if len(a.V) == 0 {
		return nil
	}
	for name, t := range map[string]*toolbox.AF32{"w": w, "x": x, "b": b, "a": a} {
		if err := acc.checkBindingSize(name, len(t.V)); err != nil {
			return err
		}
	}

	wgX := ceilDiv(outputSize, denseTile)
	wgY := ceilDiv(batchSize, denseTile)
	if maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension); wgX > maxWG || wgY > maxWG {
		return fmt.Errorf("dense dispatch of %dx%d workgroups exceeds device limit of %d per dimension", wgX, wgY, maxWG)
	}

	var bufs bufferList
	defer bufs.release()

	// A zero-sized inputSize leaves w and x empty, but zero-sized buffers
	// can't be bound, so substitute a placeholder.  The shader never reads
	// them in that case.
	wBuf, err := bufs.upload(acc, "dense-w", nonEmpty(w.V), 0)
	if err != nil {
		return err
	}
	xBuf, err := bufs.upload(acc, "dense-x", nonEmpty(x.V), 0)
	if err != nil {
		return err
	}
	bBuf, err := bufs.upload(acc, "dense-b", b.V, 0)
	if err != nil {
		return err
	}
	aSize := uint64(len(a.V)) * 4
	aBuf, err := bufs.create(acc, "dense-a", aSize, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
	if err != nil {
		return err
	}
	staging, err := bufs.create(acc, "dense-staging", aSize, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	if err != nil {
		return err
	}
	params, err := bufs.params(acc, uint32(batchSize), uint32(inputSize), uint32(outputSize))
	if err != nil {
		return err
	}

	bg, err := acc.dense.bindGroup(acc.device, wBuf, xBuf, bBuf, aBuf, params)
	if err != nil {
		return err
	}
	defer bg.Release()

	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, acc.dense, bg, uint32(wgX), uint32(wgY)); err != nil {
			return err
		}
		enc.CopyBufferToBuffer(aBuf, 0, staging, 0, aSize)
		return nil
	})
	if err != nil {
		return err
	}

	return readback(staging, a.V)
}

// ReLUActivation computes z = max(z, 0) elementwise, in place.  z may have any
// shape.
func (acc *Accelerator) ReLUActivation(z *toolbox.AF32) error {
	if err := checkAF32("z", z); err != nil {
		return err
	}
	if len(z.V) == 0 {
		return nil
	}
	if err := acc.checkBindingSize("z", len(z.V)); err != nil {
		return err
	}
	n := len(z.V)
	size := uint64(n) * 4

	var bufs bufferList
	defer bufs.release()

	zBuf, err := bufs.upload(acc, "relu-z", z.V, wgpu.BufferUsageCopySrc)
	if err != nil {
		return err
	}
	params, err := bufs.params(acc, uint32(n))
	if err != nil {
		return err
	}
	staging, err := bufs.create(acc, "relu-staging", size, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	if err != nil {
		return err
	}

	bg, err := acc.relu.bindGroup(acc.device, zBuf, params)
	if err != nil {
		return err
	}
	defer bg.Release()

	numWG := min(ceilDiv(n, reluWorkgroupSize), reluMaxWorkgroups)
	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, acc.relu, bg, uint32(numWG), 1); err != nil {
			return err
		}
		enc.CopyBufferToBuffer(zBuf, 0, staging, 0, size)
		return nil
	})
	if err != nil {
		return err
	}

	return readback(staging, z.V)
}

// checkAF32 verifies that t's storage matches its shape.
func checkAF32(name string, t *toolbox.AF32) error {
	n := 1
	for _, s := range t.Shape {
		if s < 0 {
			return fmt.Errorf("%s has invalid shape %v", name, t.Shape)
		}
		n *= s
	}
	if n != len(t.V) {
		return fmt.Errorf("%s has shape %v (%d elements) but storage of length %d", name, t.Shape, n, len(t.V))
	}
	return nil
}

// checkBindingSize verifies that a tensor of n float32s fits in a single
// storage buffer binding, and that it can be indexed with u32 in the shaders.
func (acc *Accelerator) checkBindingSize(name string, n int) error {
	if uint64(n)*4 > acc.limits.MaxStorageBufferBindingSize {
		return fmt.Errorf("%s is %d bytes, exceeding device max storage buffer binding size of %d", name, uint64(n)*4, acc.limits.MaxStorageBufferBindingSize)
	}
	// Leave headroom for the grid-stride loops' i + stride.
	if uint64(n) > math.MaxUint32-reluMaxWorkgroups*reluWorkgroupSize {
		return fmt.Errorf("%s has %d elements, too many to index with u32", name, n)
	}
	return nil
}

// submit records commands with record, then submits them to the queue.
func (acc *Accelerator) submit(record func(enc *wgpu.CommandEncoder) error) error {
	enc, err := acc.device.CreateCommandEncoder(nil)
	if err != nil {
		return fmt.Errorf("while creating command encoder: %w", err)
	}
	if err := record(enc); err != nil {
		enc.DiscardEncoding()
		return err
	}
	cmd, err := enc.Finish()
	if err != nil {
		return fmt.Errorf("while finishing command encoder: %w", err)
	}
	if _, err := acc.queue.Submit(cmd); err != nil {
		return fmt.Errorf("while submitting commands: %w", err)
	}
	return nil
}

func dispatch(enc *wgpu.CommandEncoder, k *kernel, bg *wgpu.BindGroup, wgX, wgY uint32) error {
	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		return fmt.Errorf("while beginning %s compute pass: %w", k.label, err)
	}
	pass.SetPipeline(k.pipeline)
	pass.SetBindGroup(0, bg, nil)
	pass.Dispatch(wgX, wgY, 1)
	if err := pass.End(); err != nil {
		return fmt.Errorf("while ending %s compute pass: %w", k.label, err)
	}
	return nil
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
	shader   *wgpu.ShaderModule
	bgl      *wgpu.BindGroupLayout
	layout   *wgpu.PipelineLayout
	pipeline *wgpu.ComputePipeline
}

func newKernel(device *wgpu.Device, label, wgsl string, bindings ...gputypes.BufferBindingType) (_ *kernel, retErr error) {
	k := &kernel{label: label}
	defer func() {
		if retErr != nil {
			k.release()
		}
	}()

	var err error
	k.shader, err = device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: label,
		WGSL:  wgsl,
	})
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

// bufferList tracks buffers created during a single operation so they can be
// released together.
type bufferList []*wgpu.Buffer

func (l *bufferList) release() {
	for _, b := range *l {
		b.Release()
	}
	*l = nil
}

func (l *bufferList) create(acc *Accelerator, label string, size uint64, usage gputypes.BufferUsage) (*wgpu.Buffer, error) {
	b, err := acc.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: label,
		Size:  size,
		Usage: usage,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating %s buffer: %w", label, err)
	}
	*l = append(*l, b)
	return b, nil
}

// upload creates a storage buffer holding data.  extraUsage is OR'd into the
// buffer's usage flags.
func (l *bufferList) upload(acc *Accelerator, label string, data []float32, extraUsage gputypes.BufferUsage) (*wgpu.Buffer, error) {
	b, err := l.create(acc, label, uint64(len(data))*4, wgpu.BufferUsageStorage|wgpu.BufferUsageCopyDst|extraUsage)
	if err != nil {
		return nil, err
	}
	if err := acc.queue.WriteBuffer(b, 0, f32Bytes(data)); err != nil {
		return nil, fmt.Errorf("while writing %s buffer: %w", label, err)
	}
	return b, nil
}

// params creates a 16-byte uniform buffer holding up to four u32 values, in
// the order they are declared in the kernel's Params struct.
func (l *bufferList) params(acc *Accelerator, vals ...uint32) (*wgpu.Buffer, error) {
	var data [4]uint32
	if len(vals) > len(data) {
		panic("too many params")
	}
	copy(data[:], vals)
	b, err := l.create(acc, "params", 16, wgpu.BufferUsageUniform|wgpu.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	if err := acc.queue.WriteBuffer(b, 0, u32Bytes(data[:])); err != nil {
		return nil, fmt.Errorf("while writing params buffer: %w", err)
	}
	return b, nil
}

func ceilDiv(a, b int) int {
	return (a + b - 1) / b
}

func nonEmpty(s []float32) []float32 {
	if len(s) == 0 {
		return []float32{0}
	}
	return s
}

// f32Bytes reinterprets s as bytes.  WebGPU buffers are little-endian, as are
// all platforms we support.
func f32Bytes(s []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*4)
}

func u32Bytes(s []uint32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*4)
}
