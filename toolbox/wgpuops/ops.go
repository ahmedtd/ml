package wgpuops

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Zero sets every element of t to 0.
func (acc *Accelerator) Zero(t tensor.Tensor) error {
	b, err := acc.buffer("t", t)
	if err != nil {
		return err
	}
	enc, err := acc.encoder()
	if err != nil {
		return err
	}
	enc.ClearBuffer(b.buf, 0, b.buf.Size())
	return nil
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
	enc, err := acc.encoder()
	if err != nil {
		return err
	}
	enc.CopyBufferToBuffer(b[1].buf, 0, b[0].buf, 0, uint64(b[0].n)*4)
	return nil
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

// Add computes y = a + b elementwise.
func (acc *Accelerator) Add(a, b, y tensor.Tensor) error {
	return acc.elementwise(acc.add, []string{"a", "b", "y"}, []tensor.Tensor{a, b, y}, nil, false)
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

// denseShapes validates the shapes of a dense layer's weights w (outputSize,
// inputSize) and a batch-major tensor bx (batchSize, inputSize).
func denseShapes(w, bx tensor.Tensor, bxName string) (batchSize, inputSize, outputSize int, err error) {
	if err := tensor.CheckRank("w", w, 2); err != nil {
		return 0, 0, 0, err
	}
	if err := tensor.CheckRank(bxName, bx, 2); err != nil {
		return 0, 0, 0, err
	}
	outputSize, inputSize = w.Shape()[0], w.Shape()[1]
	batchSize = bx.Shape()[0]
	if err := tensor.CheckShape(bxName, bx, batchSize, inputSize); err != nil {
		return 0, 0, 0, err
	}
	return batchSize, inputSize, outputSize, nil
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
	bufs, err := acc.buffers([]string{"x", "w", "b", "y"}, x, w, b, y)
	if err != nil {
		return err
	}
	batchSize, inputSize, outputSize, err := denseShapes(w, x, "x")
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, outputSize); err != nil {
		return err
	}
	if err := tensor.CheckShape("y", y, batchSize, outputSize); err != nil {
		return err
	}
	return acc.runTiled(acc.dense, batchSize*outputSize,
		ceilDiv(outputSize, tileSize), ceilDiv(batchSize, tileSize), bufs,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdw adds the gradient of the loss with respect to a dense layer's
// weights into djdw.  See toolbox.Accelerator.
func (acc *Accelerator) BackpropDjdw(x, djdy, djdw tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"x", "djdy", "djdw"}, x, djdy, djdw)
	if err != nil {
		return err
	}
	batchSize, inputSize, outputSize, err := denseShapes(djdw, x, "x")
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdy, batchSize, outputSize); err != nil {
		return err
	}
	return acc.runTiled(acc.djdw, outputSize*inputSize,
		ceilDiv(inputSize, tileSize), ceilDiv(outputSize, tileSize), bufs,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdx adds the gradient of the loss with respect to a dense layer's
// input into djdx.  See toolbox.Accelerator.
func (acc *Accelerator) BackpropDjdx(djdy, w, djdx tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"djdy", "w", "djdx"}, djdy, w, djdx)
	if err != nil {
		return err
	}
	batchSize, inputSize, outputSize, err := denseShapes(w, djdx, "djdx")
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdy, batchSize, outputSize); err != nil {
		return err
	}
	return acc.runTiled(acc.djdx, batchSize*inputSize,
		ceilDiv(inputSize, tileSize), ceilDiv(batchSize, tileSize), bufs,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdb adds the gradient of the loss with respect to a layer's
// biases into djdb, summing djdy over all but its last dimension.  See
// toolbox.Accelerator.
func (acc *Accelerator) BackpropDjdb(djdy, djdb tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"djdy", "djdb"}, djdy, djdb)
	if err != nil {
		return err
	}
	shape := djdy.Shape()
	if len(shape) == 0 {
		return fmt.Errorf("djdy must have rank at least 1")
	}
	outputSize := shape[len(shape)-1]
	if err := tensor.CheckShape("djdb", djdb, outputSize); err != nil {
		return err
	}
	rows := tensor.Size(shape[:len(shape)-1])

	// A split sum (see split.go), since there may be many more rows than
	// outputs: for a conv layer's bias, a row for every pixel of every image.
	tilesX := ceilDiv(outputSize, tileSize)
	maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension)
	if tilesX > maxWG {
		return fmt.Errorf("djdb dispatch of %d workgroups exceeds device limit of %d per dimension", tilesX, maxWG)
	}
	splits, splitRows := sumSplits(rows, tilesX, maxWG)
	return acc.runSplitSum(acc.colSumPartial, grid{uint32(tilesX), uint32(splits), 1},
		bufs[:1], splits, bufs[1],
		uint32(rows), uint32(outputSize), uint32(splitRows))
}
