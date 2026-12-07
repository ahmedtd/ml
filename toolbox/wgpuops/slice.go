package wgpuops

import (
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// sliceWGSL copies between the small tensor (indexed by i) and its block of
// the big one: the block for outer index o is params.block contiguous
// elements starting at o * params.bigStride + params.startOff.  With
// params.into, x is the small tensor and y the big one; otherwise the
// reverse.
var sliceWGSL = elementwiseWGSL(
	[]string{"read> x: array<f32>", "read_write> y: array<f32>"},
	"    block: u32,\n    bigStride: u32,\n    startOff: u32,\n    into: u32,\n    accumulate: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
	`        let o = i / params.block;
        let bi = o * params.bigStride + params.startOff + (i - o * params.block);
        if (params.into != 0u) {
            if (params.accumulate != 0u) {
                y[bi] = y[bi] + x[i];
            } else {
                y[bi] = x[i];
            }
        } else {
            if (params.accumulate != 0u) {
                y[i] = y[i] + x[bi];
            } else {
                y[i] = x[bi];
            }
        }`)

// Slice copies a block of x along axis into y.  See toolbox.Accelerator.
func (acc *Accelerator) Slice(x, y tensor.Tensor, axis, start int, accumulate bool) error {
	return acc.sliceCopy(x, y, axis, start, accumulate, false)
}

// SliceInto writes x into a block of y along axis.  See toolbox.Accelerator.
func (acc *Accelerator) SliceInto(x, y tensor.Tensor, axis, start int, accumulate bool) error {
	return acc.sliceCopy(x, y, axis, start, accumulate, true)
}

func (acc *Accelerator) sliceCopy(x, y tensor.Tensor, axis, start int, accumulate, into bool) error {
	bufs, err := acc.buffers([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	bigT, smallT, bigName, smallName := x, y, "x", "y"
	if into {
		bigT, smallT, bigName, smallName = y, x, "y", "x"
	}
	_, bigLen, smallLen, inner, err := tensor.SliceShapes(bigName, bigT, smallName, smallT, axis, start)
	if err != nil {
		return err
	}
	n := tensor.Size(smallT.Shape())
	if n == 0 {
		return nil
	}
	params := []uint32{uint32(n), uint32(smallLen * inner), uint32(bigLen * inner), uint32(start * inner), 0, 0}
	if into {
		params[4] = 1
	}
	if accumulate {
		params[5] = 1
	}
	return acc.run(acc.slice, elementwiseGrid(n), bufs, params, false)
}
