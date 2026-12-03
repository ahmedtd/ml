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
	"time"
	"unsafe"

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

	dense    *kernel
	djdw     *kernel
	djdx     *kernel
	colDot2  *kernel
	colSum   *kernel
	relu     *kernel
	reluGrad *kernel

	conv2d     *kernel
	conv2dDjdw *kernel
	conv2dDjdx *kernel

	// placeholder is a small buffer bound to kernel inputs that are unused
	// for a particular call (e.g. a nil dadz), since every binding in a bind
	// group must be filled.
	placeholder *wgpu.Buffer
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
	acc.djdw, err = newKernel(acc.device, "djdw", djdwWGSL, ro, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.djdx, err = newKernel(acc.device, "djdx", djdxWGSL, ro, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.colDot2, err = newKernel(acc.device, "col-dot2", colDot2WGSL, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.colSum, err = newKernel(acc.device, "col-sum-partial", colSumPartialWGSL, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.relu, err = newKernel(acc.device, "relu", reluWGSL, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.reluGrad, err = newKernel(acc.device, "relu-grad", reluGradWGSL, ro, rw, uni)
	if err != nil {
		return nil, err
	}

	acc.conv2d, err = newKernel(acc.device, "conv2d", conv2dWGSL, ro, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.conv2dDjdw, err = newKernel(acc.device, "conv2d-djdw", conv2dDjdwWGSL, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}
	acc.conv2dDjdx, err = newKernel(acc.device, "conv2d-djdx", conv2dDjdxWGSL, ro, ro, rw, uni)
	if err != nil {
		return nil, err
	}

	acc.placeholder, err = acc.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "placeholder",
		Size:  16,
		Usage: wgpu.BufferUsageStorage,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating placeholder buffer: %w", err)
	}

	return acc, nil
}

// AdapterInfo describes the adapter the Accelerator is running on.
func (acc *Accelerator) AdapterInfo() gputypes.AdapterInfo {
	return acc.adapter.Info()
}

// Close releases all GPU resources held by the Accelerator.
func (acc *Accelerator) Close() {
	if acc.placeholder != nil {
		acc.placeholder.Release()
		acc.placeholder = nil
	}
	for _, k := range []*kernel{acc.relu, acc.reluGrad, acc.colDot2, acc.colSum, acc.dense, acc.djdw, acc.djdx, acc.conv2d, acc.conv2dDjdw, acc.conv2dDjdx} {
		if k != nil {
			k.release()
		}
	}
	acc.relu, acc.reluGrad, acc.colDot2, acc.colSum = nil, nil, nil, nil
	acc.dense, acc.djdw, acc.djdx = nil, nil, nil
	acc.conv2d, acc.conv2dDjdw, acc.conv2dDjdx = nil, nil, nil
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

func dispatch(enc *wgpu.CommandEncoder, k *kernel, bg *wgpu.BindGroup, g grid) error {
	pass, err := enc.BeginComputePass(nil)
	if err != nil {
		return fmt.Errorf("while beginning %s compute pass: %w", k.label, err)
	}
	pass.SetPipeline(k.pipeline)
	pass.SetBindGroup(0, bg, nil)
	pass.Dispatch(g.x, g.y, g.z)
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

// params creates a uniform buffer holding u32 values, in the order they are
// declared in the kernel's Params struct.  The buffer is zero-padded to a
// multiple of 16 bytes, so the struct should be too.
func (l *bufferList) params(acc *Accelerator, vals ...uint32) (*wgpu.Buffer, error) {
	data := make([]uint32, max(ceilDiv(len(vals), 4), 1)*4)
	copy(data, vals)
	b, err := l.create(acc, "params", uint64(len(data))*4, wgpu.BufferUsageUniform|wgpu.BufferUsageCopyDst)
	if err != nil {
		return nil, err
	}
	if err := acc.queue.WriteBuffer(b, 0, u32Bytes(data)); err != nil {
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
