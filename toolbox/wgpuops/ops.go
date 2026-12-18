package wgpuops

import (
	"math"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Zero sets every element of t to 0.
func (acc *Accelerator) Zero(t tensor.Tensor) error {
	b, err := acc.buffer("t", t)
	if err != nil {
		return err
	}
	return acc.clearBuffer(b.buf)
}

// Copy copies src into dst, which must have the same number of elements.
func (acc *Accelerator) Copy(dst, src tensor.Tensor) error {
	b, err := acc.buffers([]string{"dst", "src"}, dst, src)
	if err != nil {
		return err
	}
	if err := tensor.CheckSameSize("dst", dst, "src", src); err != nil {
		return err
	}
	if b[0].n == 0 || b[0].id == b[1].id {
		return nil
	}
	// A kernel rather than a buffer copy: it can share the compute pass with
	// the kernels around it, and needn't wait out the earlier copies (see
	// transfer.go).
	return acc.run(acc.copy, elementwiseGrid(b[0].n), []*buffer{b[1], b[0]}, []uint32{uint32(b[0].n)}, false)
}

// elementwise runs one of the elementwise kernels over tensors ts, which
// must all have the same shape, with the kernel's bindings in the order of
// ts.  extraParams follow n in the kernel's Params.
func (acc *Accelerator) elementwise(k *kernel, names []string, ts []tensor.Tensor, extraParams []uint32, dynamic bool) error {
	bufs, err := acc.buffers(names, ts...)
	if err != nil {
		return err
	}
	for i := 1; i < len(ts); i++ {
		if err := tensor.CheckShape(names[i], ts[i], ts[0].Shape()...); err != nil {
			return err
		}
	}
	n := bufs[0].n
	if n == 0 {
		return nil
	}
	return acc.run(k, elementwiseGrid(n), bufs, append([]uint32{uint32(n)}, extraParams...), dynamic)
}

// AddInto computes dst += src elementwise.  They must have the same number
// of elements.
func (acc *Accelerator) AddInto(dst, src tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"src", "dst"}, src, dst)
	if err != nil {
		return err
	}
	if err := tensor.CheckSameSize("dst", dst, "src", src); err != nil {
		return err
	}
	if bufs[0].n == 0 {
		return nil
	}
	return acc.run(acc.addInto, elementwiseGrid(bufs[0].n), bufs, []uint32{uint32(bufs[0].n)}, false)
}

// ReLU computes y = max(x, 0) elementwise.  x and y must be distinct.
func (acc *Accelerator) ReLU(x, y tensor.Tensor) error {
	return acc.elementwise(acc.relu, []string{"x", "y"}, []tensor.Tensor{x, y}, nil, false)
}

// ReLUBackprop computes djdx += djdy where x > 0.
func (acc *Accelerator) ReLUBackprop(x, djdy, djdx tensor.Tensor) error {
	return acc.elementwise(acc.reluBackprop, []string{"x", "djdy", "djdx"}, []tensor.Tensor{x, djdy, djdx}, nil, false)
}

// AdamUpdate applies one step of the Adam optimizer.  See
// toolbox.Accelerator.
//
// The step size changes every step, so its params are rewritten each call,
// which submits the pending commands; see run.
func (acc *Accelerator) AdamUpdate(p, g, m, v tensor.Tensor, alphaT, beta1, beta2, epsilon float32) error {
	return acc.elementwise(acc.adam, []string{"g", "p", "m", "v"}, []tensor.Tensor{g, p, m, v},
		[]uint32{math.Float32bits(alphaT), math.Float32bits(beta1), math.Float32bits(beta2), math.Float32bits(epsilon)},
		true)
}

// SparseCategoricalCrossEntropyLossGradient computes the gradient of the
// mean sparse categorical cross-entropy loss with respect to the logits a.
// See toolbox.Accelerator.
func (acc *Accelerator) SparseCategoricalCrossEntropyLossGradient(y, a, djda tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"y", "a", "djda"}, y, a, djda)
	if err != nil {
		return err
	}
	if err := tensor.CheckRank("a", a, 2); err != nil {
		return err
	}
	batchSize, numClasses := a.Shape()[0], a.Shape()[1]
	if err := tensor.CheckShape("y", y, batchSize); err != nil {
		return err
	}
	if err := tensor.CheckShape("djda", djda, batchSize, numClasses); err != nil {
		return err
	}
	if batchSize == 0 || numClasses == 0 {
		return nil
	}
	return acc.run(acc.crossEntropyGrad, elementwiseGrid(batchSize), bufs,
		[]uint32{uint32(batchSize), uint32(numClasses)}, false)
}

// runTiled runs one of the tiled matrix-product kernels over a (wgX, wgY)
// grid of output tiles, unless the output is empty.
func (acc *Accelerator) runTiled(k *kernel, outSize, wgX, wgY int, bufs []*buffer, params ...uint32) error {
	if outSize == 0 {
		return nil
	}
	g, err := acc.tiledGrid(k.label, wgX, wgY)
	if err != nil {
		return err
	}
	return acc.run(k, g, bufs, params, false)
}

// Dense computes the linear part of a dense layer, y = x * transpose(w) + b.
// See toolbox.Accelerator.
func (acc *Accelerator) Dense(w, x, b, y tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"x", "b", "y"}, x, b, y)
	if err != nil {
		return err
	}
	batchSize, inputSize, outputSize, err := tensor.DenseShapes(w, x, "x")
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, outputSize); err != nil {
		return err
	}
	if err := tensor.CheckBatchShape("y", y, x, outputSize); err != nil {
		return err
	}
	if batchSize <= gemvMaxRows {
		return acc.gemv(w, bufs[0], bufs[1], bufs[2], batchSize, inputSize, outputSize)
	}
	if acc.useCoop(batchSize) {
		return acc.denseCoop(w, x, bufs[1], bufs[2], batchSize, inputSize, outputSize)
	}
	ks := acc.denseBig
	ks.quant = acc.denseQ
	wb, k, err := acc.weightBuffer("w", w, ks)
	if err != nil {
		return err
	}
	rows, cols := denseBigRows, denseBigCols
	if w.DType().IsQuant() {
		ok := false
		if batchSize > tileSize {
			// With more than one of denseQ's tiles of rows, decoding w
			// once beats decoding it for each.
			var f *buffer
			if w.DType() == tensor.F8B128 {
				if f, ok, err = acc.dequantizedF32(w); err != nil {
					return err
				}
				if ok {
					wb, k = f, ks.f32
				}
			} else {
				if f, ok, err = acc.dequantized(w); err != nil {
					return err
				}
				if ok {
					wb, k = f, ks.bf16
				}
			}
		}
		if !ok {
			// denseQ is a variant of denseWGSL, with its smaller tiles.
			rows, cols = tileSize, tileSize
		}
	}
	bufs = []*buffer{bufs[0], wb, bufs[1], bufs[2]}
	return acc.runTiled(k, batchSize*outputSize,
		ceilDiv(outputSize, cols), ceilDiv(batchSize, rows), bufs,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdw adds the gradient of the loss with respect to a dense layer's
// weights into djdw.  See toolbox.Accelerator.
func (acc *Accelerator) BackpropDjdw(x, djdy, djdw tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"x", "djdy", "djdw"}, x, djdy, djdw)
	if err != nil {
		return err
	}
	batchSize, inputSize, outputSize, err := tensor.DenseShapes(djdw, x, "x")
	if err != nil {
		return err
	}
	if err := tensor.CheckBatchShape("djdy", djdy, x, outputSize); err != nil {
		return err
	}
	return acc.runTiled(acc.djdw, outputSize*inputSize,
		ceilDiv(inputSize, tileSize), ceilDiv(outputSize, tileSize), bufs,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdx adds the gradient of the loss with respect to a dense layer's
// input into djdx.  See toolbox.Accelerator.
func (acc *Accelerator) BackpropDjdx(djdy, w, djdx tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"djdy", "djdx"}, djdy, djdx)
	if err != nil {
		return err
	}
	wb, k, err := acc.weightBuffer("w", w, weightKernels{acc.djdx, acc.djdxF16, acc.djdxBF16, acc.djdxF8, acc.djdxQ})
	if err != nil {
		return err
	}
	bufs = []*buffer{bufs[0], wb, bufs[1]}
	batchSize, inputSize, outputSize, err := tensor.DenseShapes(w, djdx, "djdx")
	if err != nil {
		return err
	}
	if err := tensor.CheckBatchShape("djdy", djdy, djdx, outputSize); err != nil {
		return err
	}
	return acc.runTiled(k, batchSize*inputSize,
		ceilDiv(inputSize, tileSize), ceilDiv(batchSize, tileSize), bufs,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdb adds the gradient of the loss with respect to a broadcast
// operand into djdb, summing djdy over the leading dimensions that djdb
// lacks.  See toolbox.Accelerator.
//
// A split sum (see split.go), since there may be many more rows than
// outputs: for a conv layer's bias, a row for every pixel of every image.
func (acc *Accelerator) BackpropDjdb(djdy, djdb tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"djdy", "djdb"}, djdy, djdb)
	if err != nil {
		return err
	}
	if err := tensor.CheckSuffix("djdb", djdb, "djdy", djdy.Shape()); err != nil {
		return err
	}
	return acc.splitColumnSum(acc.colSumPartial, bufs[:1], bufs[1])
}
