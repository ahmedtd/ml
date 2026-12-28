//go:build darwin && arm64

package mtl

import (
	"fmt"
	"unsafe"
)

// Language versions (MTLLanguageVersion).
const (
	LanguageVersion3_2 = 3<<16 + 2
	LanguageVersion4_0 = 4 << 16
)

// GPU families (MTLGPUFamily).
const (
	GPUFamilyApple7  = 1007 // M1
	GPUFamilyApple9  = 1009 // M3, M4
	GPUFamilyApple10 = 1010 // M5
	GPUFamilyMetal4  = 5002
)

// Command buffer statuses (MTLCommandBufferStatus).
const (
	StatusCompleted = 4
	StatusError     = 5
)

// resourceStorageModeShared is MTLResourceStorageModeShared, memory that
// both the CPU and GPU access: on Apple silicon, all of it.
const resourceStorageModeShared = 0

var (
	selName                          = sel("name")
	selMaxBufferLength               = sel("maxBufferLength")
	selRecommendedMaxWorkingSetSize  = sel("recommendedMaxWorkingSetSize")
	selCurrentAllocatedSize          = sel("currentAllocatedSize")
	selSupportsFamily                = sel("supportsFamily:")
	selNewCommandQueue               = sel("newCommandQueue")
	selNewBufferWithLength           = sel("newBufferWithLength:options:")
	selNewLibraryWithSource          = sel("newLibraryWithSource:options:error:")
	selSetLanguageVersion            = sel("setLanguageVersion:")
	selSetFastMathEnabled            = sel("setFastMathEnabled:")
	selFunctionNames                 = sel("functionNames")
	selNewFunctionWithName           = sel("newFunctionWithName:")
	selNewComputePipelineState       = sel("newComputePipelineStateWithFunction:error:")
	selMaxTotalThreadsPerThreadgroup = sel("maxTotalThreadsPerThreadgroup")
	selThreadExecutionWidth          = sel("threadExecutionWidth")
	selContents                      = sel("contents")
	selCommandBufferUnretained       = sel("commandBufferWithUnretainedReferences")
	selComputeCommandEncoder         = sel("computeCommandEncoder")
	selSetComputePipelineState       = sel("setComputePipelineState:")
	selSetBuffer                     = sel("setBuffer:offset:atIndex:")
	selSetBytes                      = sel("setBytes:length:atIndex:")
	selDispatchThreadgroups          = sel("dispatchThreadgroups:threadsPerThreadgroup:")
	selEndEncoding                   = sel("endEncoding")
	selCommit                        = sel("commit")
	selWaitUntilCompleted            = sel("waitUntilCompleted")
	selStatus                        = sel("status")
	selError                         = sel("error")
	selGPUStartTime                  = sel("GPUStartTime")
	selGPUEndTime                    = sel("GPUEndTime")
)

// Device is an MTLDevice.
type Device struct{ o Object }

// CreateSystemDefaultDevice returns the default Metal device.
func CreateSystemDefaultDevice() (Device, error) {
	if err := Init(); err != nil {
		return Device{}, err
	}
	var o Object
	sigP.call(fnCreateSystemDefaultDevice, unsafe.Pointer(&o))
	if o.IsNil() {
		return Device{}, fmt.Errorf("there's no Metal device")
	}
	return Device{o}, nil
}

// Release releases d.
func (d Device) Release() { d.o.Release() }

// Name is the device's name, such as "Apple M5 Pro".
func (d Device) Name() (name string) {
	WithPool(func() { name = goString(d.o.sendP(selName)) })
	return name
}

// MaxBufferLength is the largest buffer the device can create, in bytes.
func (d Device) MaxBufferLength() uint64 { return d.o.sendU(selMaxBufferLength) }

// RecommendedMaxWorkingSetSize is about how much memory the device can use
// without hurting performance, in bytes.
func (d Device) RecommendedMaxWorkingSetSize() uint64 {
	return d.o.sendU(selRecommendedMaxWorkingSetSize)
}

// CurrentAllocatedSize is how much memory the device has allocated, in
// bytes.
func (d Device) CurrentAllocatedSize() uint64 { return d.o.sendU(selCurrentAllocatedSize) }

// SupportsFamily reports whether the device is in GPU family f.
func (d Device) SupportsFamily(f uint64) bool {
	var r uint8
	send(msgB_U, d.o, selSupportsFamily, unsafe.Pointer(&r), unsafe.Pointer(&f))
	return r != 0
}

// NewCommandQueue creates a command queue.
func (d Device) NewCommandQueue() (Queue, error) {
	o := d.o.sendP(selNewCommandQueue)
	if o.IsNil() {
		return Queue{}, fmt.Errorf("couldn't create a command queue")
	}
	return Queue{o}, nil
}

// NewBuffer creates a zero-filled buffer of length bytes in shared memory.
func (d Device) NewBuffer(length uint64) (Buffer, error) {
	opts := uint64(resourceStorageModeShared)
	var o Object
	send(msgP_UU, d.o, selNewBufferWithLength, unsafe.Pointer(&o), unsafe.Pointer(&length), unsafe.Pointer(&opts))
	if o.IsNil() {
		return Buffer{}, fmt.Errorf("couldn't create a buffer of %d bytes", length)
	}
	return Buffer{o: o, ptr: o.sendP(selContents).p, n: length}, nil
}

// NewLibrary compiles MSL source at the given language version, with fast
// math on or off.
func (d Device) NewLibrary(src string, langVersion uint64, fastMath bool) (lib Library, err error) {
	WithPool(func() {
		opts := Class("MTLCompileOptions").sendP(selAlloc).sendP(selInit)
		defer opts.Release()
		send(msgV_U, opts, selSetLanguageVersion, nil, unsafe.Pointer(&langVersion))
		var fm uint8
		if fastMath {
			fm = 1
		}
		send(msgV_B, opts, selSetFastMathEnabled, nil, unsafe.Pointer(&fm))
		s := nsString(src)
		errp := new(Object)
		var o Object
		send(msgP_PPP, d.o, selNewLibraryWithSource, unsafe.Pointer(&o), unsafe.Pointer(&s), unsafe.Pointer(&opts), unsafe.Pointer(&errp))
		if o.IsNil() {
			err = nsError(*errp)
			if err == nil {
				err = fmt.Errorf("unknown error")
			}
			return
		}
		lib = Library{o}
	})
	return lib, err
}

// Library is an MTLLibrary.
type Library struct{ o Object }

// Release releases l.
func (l Library) Release() { l.o.Release() }

// FunctionNames lists the library's functions.
func (l Library) FunctionNames() (names []string) {
	WithPool(func() {
		arr := l.o.sendP(selFunctionNames)
		n := arr.sendU(selCount)
		for i := range n {
			var s Object
			send(msgP_U, arr, selObjectAtIndex, unsafe.Pointer(&s), unsafe.Pointer(&i))
			names = append(names, goString(s))
		}
	})
	return names
}

// NewComputePipeline creates a compute pipeline for the library's function
// called name.
func (d Device) NewComputePipeline(lib Library, name string) (p Pipeline, err error) {
	WithPool(func() {
		s := nsString(name)
		var fn Object
		send(msgP_P, lib.o, selNewFunctionWithName, unsafe.Pointer(&fn), unsafe.Pointer(&s))
		if fn.IsNil() {
			err = fmt.Errorf("the library has no function %s", name)
			return
		}
		defer fn.Release()
		errp := new(Object)
		var o Object
		send(msgP_PP, d.o, selNewComputePipelineState, unsafe.Pointer(&o), unsafe.Pointer(&fn), unsafe.Pointer(&errp))
		if o.IsNil() {
			err = nsError(*errp)
			if err == nil {
				err = fmt.Errorf("unknown error")
			}
			return
		}
		p = Pipeline{o}
	})
	return p, err
}

// Pipeline is an MTLComputePipelineState.
type Pipeline struct{ o Object }

// Release releases p.
func (p Pipeline) Release() { p.o.Release() }

// MaxTotalThreadsPerThreadgroup is the most threads a threadgroup of p may
// have.
func (p Pipeline) MaxTotalThreadsPerThreadgroup() uint64 {
	return p.o.sendU(selMaxTotalThreadsPerThreadgroup)
}

// ThreadExecutionWidth is p's SIMD-group size.
func (p Pipeline) ThreadExecutionWidth() uint64 { return p.o.sendU(selThreadExecutionWidth) }

// Buffer is an MTLBuffer in shared memory, and its contents.
type Buffer struct {
	o   Object
	ptr unsafe.Pointer
	n   uint64
}

// Release releases b.
func (b Buffer) Release() { b.o.Release() }

// Bytes is b's memory.
func (b Buffer) Bytes() []byte { return unsafe.Slice((*byte)(b.ptr), b.n) }

// Len is b's length in bytes.
func (b Buffer) Len() uint64 { return b.n }

// Valid reports whether b is a buffer, rather than the zero Buffer.
func (b Buffer) Valid() bool { return !b.o.IsNil() }

// Queue is an MTLCommandQueue.
type Queue struct{ o Object }

// Release releases q.
func (q Queue) Release() { q.o.Release() }

// CommandBuffer creates a command buffer that doesn't retain the resources
// its commands use (the caller keeps them alive until it completes), and a
// compute encoder for it.
func (q Queue) CommandBuffer() (cb CommandBuffer, enc Encoder, err error) {
	WithPool(func() {
		c := q.o.sendP(selCommandBufferUnretained)
		if c.IsNil() {
			err = fmt.Errorf("couldn't create a command buffer")
			return
		}
		e := c.sendP(selComputeCommandEncoder)
		if e.IsNil() {
			err = fmt.Errorf("couldn't create a compute command encoder")
			return
		}
		cb, enc = CommandBuffer{c.Retain()}, Encoder{e.Retain()}
	})
	return cb, enc, err
}

// CommandBuffer is an MTLCommandBuffer.
type CommandBuffer struct{ o Object }

// Release releases cb.
func (cb CommandBuffer) Release() { cb.o.Release() }

// Commit submits cb.
func (cb CommandBuffer) Commit() { cb.o.sendV(selCommit) }

// WaitUntilCompleted waits for cb to finish.
func (cb CommandBuffer) WaitUntilCompleted() { cb.o.sendV(selWaitUntilCompleted) }

// Status is cb's MTLCommandBufferStatus.
func (cb CommandBuffer) Status() uint64 { return cb.o.sendU(selStatus) }

// Err returns cb's error, if it failed.
func (cb CommandBuffer) Err() (err error) {
	WithPool(func() { err = nsError(cb.o.sendP(selError)) })
	return err
}

// GPUTime returns how long cb ran on the GPU, in seconds.
func (cb CommandBuffer) GPUTime() float64 {
	var start, end float64
	send(msgD, cb.o, selGPUStartTime, unsafe.Pointer(&start))
	send(msgD, cb.o, selGPUEndTime, unsafe.Pointer(&end))
	return end - start
}

// Encoder is an MTLComputeCommandEncoder.
type Encoder struct{ o Object }

// Release releases e.
func (e Encoder) Release() { e.o.Release() }

// SetPipeline sets the pipeline of the dispatches that follow.
func (e Encoder) SetPipeline(p Pipeline) {
	send(msgV_P, e.o, selSetComputePipelineState, nil, unsafe.Pointer(&p.o))
}

// SetBuffer binds b, from byte offset off, at buffer index i.
func (e Encoder) SetBuffer(b Buffer, off, i uint64) {
	send(msgV_PUU, e.o, selSetBuffer, nil, unsafe.Pointer(&b.o), unsafe.Pointer(&off), unsafe.Pointer(&i))
}

// SetBytes binds a copy of data, at most 4 KiB, at buffer index i.
func (e Encoder) SetBytes(data []byte, i uint64) {
	p := unsafe.Pointer(unsafe.SliceData(data))
	n := uint64(len(data))
	send(msgV_PUU, e.o, selSetBytes, nil, unsafe.Pointer(&p), unsafe.Pointer(&n), unsafe.Pointer(&i))
}

// Dispatch dispatches grid threadgroups of threads threads each.
func (e Encoder) Dispatch(grid, threads Size) {
	send(msgV_SS, e.o, selDispatchThreadgroups, nil, unsafe.Pointer(&grid), unsafe.Pointer(&threads))
}

// EndEncoding ends the encoder.
func (e Encoder) EndEncoding() { e.o.sendV(selEndEncoding) }
