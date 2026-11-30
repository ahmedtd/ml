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

	return acc.runMatmul("dense", batchSize, outputSize, inputSize, x.V, nil, w.V, b.V, a.V)
}

// BackpropDjdw is the equivalent of simdops.Accelerator.BackpropDjdw:
//
//	djdw[i, j] = sum_k djdaT[i, k] * dadzT[i, k] * xT[j, k]
//
// Shapes:
//   - xT: (InputSize, BatchSize), the transposed layer input
//   - djdaT: (OutputSize, BatchSize), the transposed gradient of the loss wrt a
//   - dadzT: (OutputSize, BatchSize), the transposed activation gradient
//   - djdw: (OutputSize, InputSize), output
func (acc *Accelerator) BackpropDjdw(xT, djdaT, dadzT, djdw *array.AF32) error {
	if err := array.CheckRank("xT", xT, 2); err != nil {
		return err
	}
	if err := array.CheckRank("djdaT", djdaT, 2); err != nil {
		return err
	}
	inputSize, batchSize := xT.Shape[0], xT.Shape[1]
	outputSize := djdaT.Shape[0]
	if err := array.CheckShape("djdaT", djdaT, outputSize, batchSize); err != nil {
		return err
	}
	var dadzTV []float32
	if dadzT != nil {
		if err := array.CheckShape("dadzT", dadzT, outputSize, batchSize); err != nil {
			return err
		}
		dadzTV = dadzT.V
	}
	if err := array.CheckShape("djdw", djdw, outputSize, inputSize); err != nil {
		return err
	}

	return acc.runMatmul("djdw", outputSize, inputSize, batchSize, djdaT.V, dadzTV, xT.V, nil, djdw.V)
}

// BackpropDjdb is the equivalent of simdops.Accelerator.BackpropDjdb:
//
//	djdb[i] = sum_k djdaT[i, k] * dadzT[i, k]
//
// Shapes:
//   - djdaT: (OutputSize, BatchSize), the transposed gradient of the loss wrt a
//   - dadzT: (OutputSize, BatchSize), the transposed activation gradient
//   - djdb: (OutputSize) or (OutputSize, 1), output
func (acc *Accelerator) BackpropDjdb(djdaT, dadzT, djdb *array.AF32) error {
	if err := array.CheckRank("djdaT", djdaT, 2); err != nil {
		return err
	}
	outputSize, batchSize := djdaT.Shape[0], djdaT.Shape[1]
	var dadzTV []float32
	if dadzT != nil {
		if err := array.CheckShape("dadzT", dadzT, outputSize, batchSize); err != nil {
			return err
		}
		dadzTV = dadzT.V
	}
	if array.CheckShape("djdb", djdb, outputSize) != nil && array.CheckShape("djdb", djdb, outputSize, 1) != nil {
		return fmt.Errorf("djdb has shape %v, want [%d] or [%d 1]", djdb.Shape, outputSize, outputSize)
	}

	return acc.runRowDot2("djdb", outputSize, batchSize, djdaT.V, dadzTV, djdb.V)
}

// BackpropDjdx is the equivalent of simdops.Accelerator.BackpropDjdx:
//
//	djdx[k, j] = sum_i djda[k, i] * dadz[k, i] * wT[j, i]
//
// Shapes:
//   - djda: (BatchSize, OutputSize), the gradient of the loss wrt a
//   - dadz: (BatchSize, OutputSize), the activation gradient
//   - wT: (InputSize, OutputSize), the transposed layer weights
//   - djdx: (BatchSize, InputSize), output
func (acc *Accelerator) BackpropDjdx(djda, dadz, wT, djdx *array.AF32) error {
	if err := array.CheckRank("djda", djda, 2); err != nil {
		return err
	}
	if err := array.CheckRank("wT", wT, 2); err != nil {
		return err
	}
	batchSize, outputSize := djda.Shape[0], djda.Shape[1]
	inputSize := wT.Shape[0]
	var dadzV []float32
	if dadz != nil {
		if err := array.CheckShape("dadz", dadz, batchSize, outputSize); err != nil {
			return err
		}
		dadzV = dadz.V
	}
	if err := array.CheckShape("wT", wT, inputSize, outputSize); err != nil {
		return err
	}
	if err := array.CheckShape("djdx", djdx, batchSize, inputSize); err != nil {
		return err
	}

	return acc.runMatmul("djdx", batchSize, inputSize, outputSize, djda.V, dadzV, wT.V, nil, djdx.V)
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
		if err := dispatch(enc, acc.reluGrad, bg, uint32(numWG), 1); err != nil {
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

// runMatmul computes out = (l ⊙ g) * transpose(r) + bias on the GPU; see
// matmulWGSL.  l and g are (m, k), r is (n, k), bias is (n), out is (m, n).
// g and bias may be nil.  All dimensions must already have been validated
// against the slice lengths.
func (acc *Accelerator) runMatmul(label string, m, n, k int, l, g, r, bias, out []float32) error {
	if len(out) == 0 {
		return nil
	}
	for _, s := range []struct {
		name string
		v    []float32
	}{{"lhs", l}, {"gate", g}, {"rhs", r}, {"bias", bias}, {"out", out}} {
		if err := acc.checkBindingSize(label+" "+s.name, len(s.v)); err != nil {
			return err
		}
	}

	wgX := ceilDiv(n, matmulTile)
	wgY := ceilDiv(m, matmulTile)
	if maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension); wgX > maxWG || wgY > maxWG {
		return fmt.Errorf("%s dispatch of %dx%d workgroups exceeds device limit of %d per dimension", label, wgX, wgY, maxWG)
	}

	var bufs bufferList
	defer bufs.release()

	// If k == 0, l and r are empty, but zero-sized buffers can't be bound.
	// The shader never reads them in that case.
	lBuf, err := bufs.upload(acc, label+"-lhs", nonEmpty(l), 0)
	if err != nil {
		return err
	}
	rBuf, err := bufs.upload(acc, label+"-rhs", nonEmpty(r), 0)
	if err != nil {
		return err
	}

	var flags uint32
	gBuf := acc.placeholder
	if g != nil {
		flags |= matmulFlagGate
		gBuf, err = bufs.upload(acc, label+"-gate", nonEmpty(g), 0)
		if err != nil {
			return err
		}
	}
	biasBuf := acc.placeholder
	if bias != nil {
		flags |= matmulFlagBias
		biasBuf, err = bufs.upload(acc, label+"-bias", bias, 0)
		if err != nil {
			return err
		}
	}

	outSize := uint64(len(out)) * 4
	outBuf, err := bufs.create(acc, label+"-out", outSize, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
	if err != nil {
		return err
	}
	staging, err := bufs.create(acc, label+"-staging", outSize, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	if err != nil {
		return err
	}
	params, err := bufs.params(acc, uint32(m), uint32(n), uint32(k), flags)
	if err != nil {
		return err
	}

	bg, err := acc.matmul.bindGroup(acc.device, lBuf, gBuf, rBuf, biasBuf, outBuf, params)
	if err != nil {
		return err
	}
	defer bg.Release()

	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, acc.matmul, bg, uint32(wgX), uint32(wgY)); err != nil {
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

// runRowDot2 computes out[r] = sum_t x[r, t] * y[r, t] on the GPU, for (m, k)
// x and y.  y may be nil, in which case it is treated as all ones.
func (acc *Accelerator) runRowDot2(label string, m, k int, x, y, out []float32) error {
	if len(out) == 0 {
		return nil
	}
	if k == 0 {
		clear(out)
		return nil
	}
	for _, s := range []struct {
		name string
		v    []float32
	}{{"x", x}, {"y", y}, {"out", out}} {
		if err := acc.checkBindingSize(label+" "+s.name, len(s.v)); err != nil {
			return err
		}
	}

	var bufs bufferList
	defer bufs.release()

	xBuf, err := bufs.upload(acc, label+"-x", x, 0)
	if err != nil {
		return err
	}
	var hasY uint32
	yBuf := acc.placeholder
	if y != nil {
		hasY = 1
		yBuf, err = bufs.upload(acc, label+"-y", y, 0)
		if err != nil {
			return err
		}
	}
	outSize := uint64(len(out)) * 4
	outBuf, err := bufs.create(acc, label+"-out", outSize, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
	if err != nil {
		return err
	}
	staging, err := bufs.create(acc, label+"-staging", outSize, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	if err != nil {
		return err
	}
	params, err := bufs.params(acc, uint32(m), uint32(k), hasY)
	if err != nil {
		return err
	}

	bg, err := acc.rowDot2.bindGroup(acc.device, xBuf, yBuf, outBuf, params)
	if err != nil {
		return err
	}
	defer bg.Release()

	numWG := min(m, int(acc.limits.MaxComputeWorkgroupsPerDimension))
	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, acc.rowDot2, bg, uint32(numWG), 1); err != nil {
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
