package wgpuops

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/gogpu/wgpu"
)

// Dense computes the linear part of a dense layer, a = x * transpose(w) + b:
//
//	a[k, i] = sum_j w[i, j] * x[k, j] + b[i]
//
// Shapes follow toolbox.Layer.Apply:
//   - w: (OutputSize, InputSize)
//   - x: (BatchSize, InputSize)
//   - b: (OutputSize)
//   - a: (BatchSize, OutputSize)
func (acc *Accelerator) Dense(w, x, b, a *array.AF32) error {
	if err := array.CheckRank("w", w, 2); err != nil {
		return err
	}
	if err := array.CheckRank("x", x, 2); err != nil {
		return err
	}
	outputSize, inputSize := w.Shape[0], w.Shape[1]
	batchSize := x.Shape[0]
	if err := array.CheckShape("x", x, batchSize, inputSize); err != nil {
		return err
	}
	if err := array.CheckShape("b", b, outputSize); err != nil {
		return err
	}
	if err := array.CheckShape("a", a, batchSize, outputSize); err != nil {
		return err
	}

	return acc.runKernel("dense", acc.dense,
		ceilDiv(outputSize, tileSize), ceilDiv(batchSize, tileSize),
		[][]float32{x.V, w.V, b.V}, a.V,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdw computes the gradient of the loss with respect to a dense
// layer's weights:
//
//	djdw[i, j] = sum_k djda[k, i] * dadz[k, i] * x[k, j]
//
// Shapes:
//   - x: (BatchSize, InputSize), the layer input
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to treat
//     it as all ones
//   - djdw: (OutputSize, InputSize), output
func (acc *Accelerator) BackpropDjdw(x, djda, dadz, djdw *array.AF32) error {
	if err := array.CheckRank("x", x, 2); err != nil {
		return err
	}
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	batchSize, inputSize := x.Shape[0], x.Shape[1]
	outputSize := djda.Shape[1]
	if err := array.CheckShape("djda", djda, batchSize, outputSize); err != nil {
		return err
	}
	var dadzV []float32
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
		dadzV = dadz.V
	}
	if err := array.CheckShape("djdw", djdw, outputSize, inputSize); err != nil {
		return err
	}

	return acc.runKernel("djdw", acc.djdw,
		ceilDiv(inputSize, tileSize), ceilDiv(outputSize, tileSize),
		[][]float32{x.V, djda.V, dadzV}, djdw.V,
		uint32(batchSize), uint32(inputSize), uint32(outputSize), boolU32(dadz != nil))
}

// BackpropDjdb computes the gradient of the loss with respect to a dense
// layer's biases:
//
//	djdb[i] = sum_k djda[k, i] * dadz[k, i]
//
// Shapes:
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to treat
//     it as all ones
//   - djdb: (OutputSize) or (OutputSize, 1), output
func (acc *Accelerator) BackpropDjdb(djda, dadz, djdb *array.AF32) error {
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	batchSize, outputSize := djda.Shape[0], djda.Shape[1]
	var dadzV []float32
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
		dadzV = dadz.V
	}
	if array.CheckShape("djdb", djdb, outputSize) != nil && array.CheckShape("djdb", djdb, outputSize, 1) != nil {
		return fmt.Errorf("djdb has shape %v, want [%d] or [%d 1]", djdb.Shape, outputSize, outputSize)
	}

	// A split sum (see split.go), since the batch may be much longer than
	// the output: for a conv layer's bias it is every pixel of every image.
	tilesX := ceilDiv(outputSize, tileSize)
	maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension)
	if tilesX > maxWG {
		return fmt.Errorf("djdb dispatch of %d workgroups exceeds device limit of %d per dimension", tilesX, maxWG)
	}
	splits, splitRows := sumSplits(batchSize, tilesX, maxWG)
	return acc.runSplitSum("djdb", acc.colSum, grid{uint32(tilesX), uint32(splits), 1},
		[][]float32{djda.V, dadzV}, splits, djdb.V[:outputSize],
		uint32(batchSize), uint32(outputSize), boolU32(dadz != nil), uint32(splitRows))
}

// BackpropDjdx computes the gradient of the loss with respect to a dense
// layer's input:
//
//	djdx[k, j] = sum_i djda[k, i] * dadz[k, i] * w[i, j]
//
// Shapes:
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient, or nil to treat
//     it as all ones
//   - w: (OutputSize, InputSize), the layer weights
//   - djdx: (BatchSize, InputSize), output
func (acc *Accelerator) BackpropDjdx(djda, dadz, w, djdx *array.AF32) error {
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	if err := array.CheckRank("w", w, 2); err != nil {
		return err
	}
	batchSize, outputSize := djda.Shape[0], djda.Shape[1]
	inputSize := w.Shape[1]
	var dadzV []float32
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
		dadzV = dadz.V
	}
	if err := array.CheckShape("w", w, outputSize, inputSize); err != nil {
		return err
	}
	if err := array.CheckShape("djdx", djdx, batchSize, inputSize); err != nil {
		return err
	}

	return acc.runKernel("djdx", acc.djdx,
		ceilDiv(inputSize, tileSize), ceilDiv(batchSize, tileSize),
		[][]float32{djda.V, dadzV, w.V}, djdx.V,
		uint32(batchSize), uint32(inputSize), uint32(outputSize), boolU32(dadz != nil))
}

// ReLUActivation computes z = max(z, 0) elementwise, in place.  z may have any
// shape.
func (acc *Accelerator) ReLUActivation(z *array.AF32) error {
	if err := array.CheckStorage("z", z); err != nil {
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
		if err := dispatch(enc, acc.relu, bg, grid{uint32(numWG), 1, 1}); err != nil {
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

// ReLUActivationGradient computes the derivative of ReLU at z, elementwise:
//
//	dadz[i] = 1 if z[i] > 0, else 0
//
// z may have any shape; dadz (output) must have the same shape.
func (acc *Accelerator) ReLUActivationGradient(z, dadz *array.AF32) error {
	if err := array.CheckStorage("z", z); err != nil {
		return err
	}
	if err := array.CheckShape("dadz", dadz, z.Shape...); err != nil {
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

	zBuf, err := bufs.upload(acc, "relu-grad-z", z.V, 0)
	if err != nil {
		return err
	}
	dadzBuf, err := bufs.create(acc, "relu-grad-dadz", size, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
	if err != nil {
		return err
	}
	params, err := bufs.params(acc, uint32(n))
	if err != nil {
		return err
	}
	staging, err := bufs.create(acc, "relu-grad-staging", size, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	if err != nil {
		return err
	}

	bg, err := acc.reluGrad.bindGroup(acc.device, zBuf, dadzBuf, params)
	if err != nil {
		return err
	}
	defer bg.Release()

	numWG := min(ceilDiv(n, reluWorkgroupSize), reluMaxWorkgroups)
	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, acc.reluGrad, bg, grid{uint32(numWG), 1, 1}); err != nil {
			return err
		}
		enc.CopyBufferToBuffer(dadzBuf, 0, staging, 0, size)
		return nil
	})
	if err != nil {
		return err
	}

	return readback(staging, dadz.V[:n])
}

// runKernel runs k over a (wgX, wgY) grid of workgroups and reads its output
// back into out.  If wgY is too large for one dispatch dimension, it is folded
// over y and z (see tiledGrid), so k must use the folded row tile index.  k's bindings must be, in order: one read-only storage
// buffer per entry of inputs, the read-write output buffer, and the uniform
// params buffer, which is filled from params.
//
// A nil input is bound to the placeholder buffer; the kernel must not read it
// (see e.g. the hasDadz params).
func (acc *Accelerator) runKernel(label string, k *kernel, wgX, wgY int, inputs [][]float32, out []float32, params ...uint32) error {
	if len(out) == 0 {
		return nil
	}
	g, err := acc.tiledGrid(label, wgX, wgY)
	if err != nil {
		return err
	}
	if err := acc.checkBindingSize(label+" output", len(out)); err != nil {
		return err
	}

	var bufs bufferList
	defer bufs.release()

	var bindings []*wgpu.Buffer
	for n, in := range inputs {
		if in == nil {
			bindings = append(bindings, acc.placeholder)
			continue
		}
		name := fmt.Sprintf("%s input %d", label, n)
		if err := acc.checkBindingSize(name, len(in)); err != nil {
			return err
		}
		// Zero-sized buffers can't be bound.  An input is only empty if a
		// dimension the kernel loops over is 0, so it is never read.
		buf, err := bufs.upload(acc, name, nonEmpty(in), 0)
		if err != nil {
			return err
		}
		bindings = append(bindings, buf)
	}

	outSize := uint64(len(out)) * 4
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
	bindings = append(bindings, outBuf, paramsBuf)

	bg, err := k.bindGroup(acc.device, bindings...)
	if err != nil {
		return err
	}
	defer bg.Release()

	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, k, bg, g); err != nil {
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

func boolU32(b bool) uint32 {
	if b {
		return 1
	}
	return 0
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
