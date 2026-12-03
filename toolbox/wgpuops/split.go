package wgpuops

import (
	"fmt"

	"github.com/gogpu/wgpu"
)

// Some outputs are small but are each a sum over many rows: a conv layer's
// weight and bias gradients sum over every output pixel of the batch.  One
// invocation (or workgroup) per output would leave most of the GPU idle, so
// these sums are split: a first kernel computes partial sums over splits of
// the rows, laid out as a (splits, n) matrix, and colDot2WGSL adds them up.

const (
	// splitTargetWorkgroups is roughly how many workgroups a split sum's
	// first kernel aims to launch.  It only needs to be enough to fill a
	// large GPU several times over.
	splitTargetWorkgroups = 1024

	// splitMinRows is the fewest rows each split sums over, so that the
	// per-split overhead stays small, as does the partial sums buffer.
	splitMinRows = 256
)

// sumSplits chooses how to split a sum over m rows, for a kernel that
// launches tiles workgroups per split, with at most maxSplits splits.
// splitRows is a multiple of the tile size, and splits*splitRows covers m
// with every split nonempty (or a single empty split if m is 0).
func sumSplits(m, tiles, maxSplits int) (splits, splitRows int) {
	if m <= 0 {
		return 1, tileSize
	}
	splits = ceilDiv(splitTargetWorkgroups, tiles)
	splits = max(min(splits, ceilDiv(m, splitMinRows), maxSplits), 1)
	splitRows = ceilDiv(ceilDiv(m, splits), tileSize) * tileSize
	return ceilDiv(m, splitRows), splitRows
}

// runSplitSum runs a split sum and reads the result back into out, which has
// n elements.  k is the first kernel, run over grid g; its bindings must be,
// in order: one read-only storage buffer per entry of inputs, the read-write
// (splits, n) partial sums buffer, and the uniform params buffer, which is
// filled from params.  A nil input is bound to the placeholder buffer.
func (acc *Accelerator) runSplitSum(label string, k *kernel, g grid, inputs [][]float32, splits int, out []float32, params ...uint32) error {
	n := len(out)
	if n == 0 {
		return nil
	}
	if err := acc.checkBindingSize(label+" partial sums", splits*n); err != nil {
		return err
	}

	var bufs bufferList
	defer bufs.release()

	var bindings []*wgpu.Buffer
	for i, in := range inputs {
		if in == nil {
			bindings = append(bindings, acc.placeholder)
			continue
		}
		name := fmt.Sprintf("%s input %d", label, i)
		if err := acc.checkBindingSize(name, len(in)); err != nil {
			return err
		}
		buf, err := bufs.upload(acc, name, nonEmpty(in), 0)
		if err != nil {
			return err
		}
		bindings = append(bindings, buf)
	}

	partialBuf, err := bufs.create(acc, label+" partial sums", uint64(splits*n)*4, wgpu.BufferUsageStorage)
	if err != nil {
		return err
	}
	outSize := uint64(n) * 4
	outBuf, err := bufs.create(acc, label+" output", outSize, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
	if err != nil {
		return err
	}
	staging, err := bufs.create(acc, label+" staging", outSize, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	if err != nil {
		return err
	}
	paramsBuf, err := bufs.params(acc, params...)
	if err != nil {
		return err
	}
	reduceParamsBuf, err := bufs.params(acc, uint32(splits), uint32(n), 0 /* hasY */)
	if err != nil {
		return err
	}

	bg, err := k.bindGroup(acc.device, append(bindings, partialBuf, paramsBuf)...)
	if err != nil {
		return err
	}
	defer bg.Release()
	reduceBG, err := acc.colDot2.bindGroup(acc.device, partialBuf, acc.placeholder, outBuf, reduceParamsBuf)
	if err != nil {
		return err
	}
	defer reduceBG.Release()

	reduceGrid := grid{uint32(min(ceilDiv(n, colDot2WorkgroupSize), colDot2MaxWorkgroups)), 1, 1}
	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, k, bg, g); err != nil {
			return err
		}
		if err := dispatch(enc, acc.colDot2, reduceBG, reduceGrid); err != nil {
			return err
		}
		enc.CopyBufferToBuffer(outBuf, 0, staging, 0, outSize)
		return nil
	})
	if err != nil {
		return err
	}
	return readback(staging, out)
}
