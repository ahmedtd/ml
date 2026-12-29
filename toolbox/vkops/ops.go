package vkops

// The operations' host code follows wgpuops's, for the same kernels, whose
// documentation (in wgpuops) explains their params and grids.

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

const (
	tileSize     = wgpuops.TileSize
	denseBigRows = wgpuops.DenseBigRows
	denseBigCols = wgpuops.DenseBigCols
)

// Zero sets every element of t to 0.
func (acc *Accelerator) Zero(t tensor.Tensor) error {
	b, err := acc.buffer("t", t)
	if err != nil {
		return err
	}
	return acc.clearBuffer(b)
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
	return acc.run(acc.copy, elementwiseGrid(b[0].n), []*buffer{b[1], b[0]}, []uint32{uint32(b[0].n)}, false)
}

// elementwise runs one of the elementwise kernels over tensors ts, which
// must all have the same shape, with the kernel's bindings in the order of
// ts.  extraParams follow n in the kernel's Params.
func (acc *Accelerator) elementwise(k *kernel, names []string, ts []tensor.Tensor, extraParams []uint32) error {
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
	return acc.run(k, elementwiseGrid(n), bufs, append([]uint32{uint32(n)}, extraParams...), false)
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

// ReLU computes y = max(x, 0) elementwise.
func (acc *Accelerator) ReLU(x, y tensor.Tensor) error {
	return acc.elementwise(acc.relu, []string{"x", "y"}, []tensor.Tensor{x, y}, nil)
}

// ReLUBackprop computes djdx += djdy where x > 0.
func (acc *Accelerator) ReLUBackprop(x, djdy, djdx tensor.Tensor) error {
	return acc.elementwise(acc.reluBackprop, []string{"x", "djdy", "djdx"}, []tensor.Tensor{x, djdy, djdx}, nil)
}

// AdamUpdate applies one step of the Adam optimizer.  See
// toolbox.Accelerator.
func (acc *Accelerator) AdamUpdate(p, g, m, v tensor.Tensor, alphaT, beta1, beta2, epsilon float32) error {
	return acc.elementwise(acc.adam, []string{"g", "p", "m", "v"}, []tensor.Tensor{g, p, m, v},
		[]uint32{math.Float32bits(alphaT), math.Float32bits(beta1), math.Float32bits(beta2), math.Float32bits(epsilon)})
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
	if batchSize <= wgpuops.GemvMaxRows {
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
			// denseQ is a variant of wgpuops's dense kernel, with its
			// smaller tiles.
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
	if batchSize*inputSize*outputSize > 0 && acc.useCoop(outputSize) {
		// djdw += transpose(djdy) x.
		return acc.matMulCoop(acc.coop.matmulAccTransA, djdy, x, bufs[2], matmul.Geometry{
			Params: matmul.Params{TransA: true, Accumulate: true},
			Batch:  1, M: outputSize, K: batchSize, N: inputSize,
		})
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
	batchSize, inputSize, outputSize, err := tensor.DenseShapes(w, djdx, "djdx")
	if err != nil {
		return err
	}
	if err := tensor.CheckBatchShape("djdy", djdy, djdx, outputSize); err != nil {
		return err
	}
	if batchSize*inputSize*outputSize > 0 && acc.useCoop(batchSize) {
		// djdx += djdy w.
		return acc.matMulCoop(acc.coop.matmulAcc, djdy, w, bufs[1], matmul.Geometry{
			Params: matmul.Params{Accumulate: true},
			Batch:  1, M: batchSize, K: outputSize, N: inputSize,
		})
	}
	wb, k, err := acc.weightBuffer("w", w, weightKernels{acc.djdx, acc.djdxF16, acc.djdxBF16, acc.djdxF8, acc.djdxQ})
	if err != nil {
		return err
	}
	bufs = []*buffer{bufs[0], wb, bufs[1]}
	return acc.runTiled(k, batchSize*inputSize,
		ceilDiv(inputSize, tileSize), ceilDiv(batchSize, tileSize), bufs,
		uint32(batchSize), uint32(inputSize), uint32(outputSize))
}

// BackpropDjdb adds the gradient of the loss with respect to a broadcast
// operand into djdb, summing djdy over the leading dimensions that djdb
// lacks.  See toolbox.Accelerator.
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

// Split sums: see wgpuops's split.go.
const (
	splitTargetWorkgroups = 1024
	splitMinRows          = 256
)

// sumSplits chooses how to split a sum over m rows, for a kernel that
// launches tiles workgroups per split, with at most maxSplits splits.
func sumSplits(m, tiles, maxSplits int) (splits, splitRows int) {
	if m <= 0 {
		return 1, tileSize
	}
	splits = ceilDiv(splitTargetWorkgroups, tiles)
	splits = max(min(splits, ceilDiv(m, splitMinRows), maxSplits), 1)
	splitRows = ceilDiv(ceilDiv(m, splits), tileSize) * tileSize
	return ceilDiv(m, splitRows), splitRows
}

// runSplitSum records a split sum, adding the result into out.  k is the
// first kernel, run over grid g; its bindings must be, in order: inputs, the
// read-write (splits, out.n) partial sums buffer, and the params.
func (acc *Accelerator) runSplitSum(k *kernel, g grid, inputs []*buffer, splits int, out *buffer, params ...uint32) error {
	n := out.n
	if n == 0 {
		return nil
	}
	refs := append(append([]*buffer(nil), inputs...), out)
	partial, err := acc.scratch(cacheKey(k.label, refs, params), refs, splits*n)
	if err != nil {
		return err
	}
	if err := acc.run(k, g, append(append([]*buffer(nil), inputs...), partial), params, false); err != nil {
		return err
	}
	reduceGrid := grid{uint32(min(ceilDiv(n, wgpuops.ColSumAccumulateWorkgroupSize), wgpuops.ColSumAccumulateMaxWorkgroups)), 1, 1}
	return acc.run(acc.colSumAccumulate, reduceGrid, []*buffer{partial, out}, []uint32{uint32(splits), uint32(n)}, false)
}

// splitColumnSum adds the column sums of the inputs, viewed as (rows, out.n)
// matrices, into out, using split partial-sum kernel k.
func (acc *Accelerator) splitColumnSum(k *kernel, inputs []*buffer, out *buffer) error {
	n := out.n
	if n == 0 {
		return nil
	}
	rows := inputs[0].n / n
	tilesX := ceilDiv(n, tileSize)
	if tilesX > acc.maxWorkgroups {
		return fmt.Errorf("%s dispatch of %d workgroups exceeds device limit of %d per dimension", k.label, tilesX, acc.maxWorkgroups)
	}
	splits, splitRows := sumSplits(rows, tilesX, acc.maxWorkgroups)
	return acc.runSplitSum(k, grid{uint32(tilesX), uint32(splits), 1},
		inputs, splits, out,
		uint32(rows), uint32(n), uint32(splitRows))
}

// Conv2D computes a 2D convolution plus bias.  See toolbox.Accelerator.
func (acc *Accelerator) Conv2D(w, x, b, y tensor.Tensor, p conv.Params) error {
	bufs, err := acc.buffers([]string{"x", "w", "b", "y"}, x, w, b, y)
	if err != nil {
		return err
	}
	g, err := conv.NewGeometry("x", x.Shape(), "w", w.Shape(), p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, g.Cout); err != nil {
		return err
	}
	if err := tensor.CheckShape("y", y, g.OutputShape()...); err != nil {
		return err
	}
	m := g.N * g.OH * g.OW
	return acc.runTiled(acc.conv2d, m*g.Cout,
		ceilDiv(g.Cout, tileSize), ceilDiv(m, tileSize), bufs,
		convParams(g, 0)...)
}

// Conv2DBackpropDjdw adds the gradient of the loss with respect to a
// convolution's weights into djdw.  See toolbox.Accelerator.
func (acc *Accelerator) Conv2DBackpropDjdw(x, djdy, djdw tensor.Tensor, p conv.Params) error {
	bufs, err := acc.buffers([]string{"x", "djdy", "djdw"}, x, djdy, djdw)
	if err != nil {
		return err
	}
	g, err := conv.NewGeometry("x", x.Shape(), "djdw", djdw.Shape(), p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}
	m := g.N * g.OH * g.OW
	tilesX, tilesY := ceilDiv(g.K(), tileSize), ceilDiv(g.Cout, tileSize)
	splits, splitRows := sumSplits(m, tilesX*tilesY, acc.maxWorkgroups/tilesX)
	wg, err := acc.tiledGrid("conv2d-djdw", tilesX*splits, tilesY)
	if err != nil {
		return err
	}
	return acc.runSplitSum(acc.conv2dDjdw, wg, bufs[:2], splits, bufs[2],
		convParams(g, splitRows)...)
}

// Conv2DBackpropDjdx adds the gradient of the loss with respect to a
// convolution's input into djdx.  See toolbox.Accelerator.
func (acc *Accelerator) Conv2DBackpropDjdx(djdy, w, djdx tensor.Tensor, p conv.Params) error {
	bufs, err := acc.buffers([]string{"djdy", "w", "djdx"}, djdy, w, djdx)
	if err != nil {
		return err
	}
	g, err := conv.NewGeometry("djdx", djdx.Shape(), "w", w.Shape(), p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}
	pixels := g.N * g.H * g.W
	return acc.runTiled(acc.conv2dDjdx, pixels*g.Cin,
		ceilDiv(g.Cin, tileSize), ceilDiv(pixels, tileSize), bufs,
		convParams(g, 0)...)
}

// convParams packs g and splitRows in the order of the conv kernels' Params.
func convParams(g conv.Geometry, splitRows int) []uint32 {
	return []uint32{
		uint32(g.N), uint32(g.H), uint32(g.W), uint32(g.Cin),
		uint32(g.OH), uint32(g.OW), uint32(g.KH), uint32(g.KW),
		uint32(g.Cout), uint32(g.StrideH), uint32(g.StrideW), uint32(g.PadH),
		uint32(g.PadW), uint32(g.N * g.OH * g.OW), uint32(g.K()), uint32(g.N * g.H * g.W),
		uint32(g.KH * g.KW * g.Cout), uint32(splitRows), 0, 0,
	}
}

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

// Rope applies rotary position embeddings.  See toolbox.Accelerator.
func (acc *Accelerator) Rope(x, cos, sin, y tensor.Tensor, inverse, accumulate bool) error {
	bufs, err := acc.buffers([]string{"x", "cos", "sin", "y"}, x, cos, sin, y)
	if err != nil {
		return err
	}
	T, H, half, err := tensor.RopeShapes(x, cos, sin, y)
	if err != nil {
		return err
	}
	n := tensor.Size(x.Shape()) / 2
	if n == 0 {
		return nil
	}
	params := []uint32{uint32(n), uint32(half), uint32(H), uint32(T), 0, 0}
	if inverse {
		params[4] = 1
	}
	if accumulate {
		params[5] = 1
	}
	return acc.run(acc.rope, elementwiseGrid(n), bufs, params, false)
}

// Embedding looks up a row of w for each token ID.  See toolbox.Accelerator.
func (acc *Accelerator) Embedding(w, ids, y tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"ids", "y"}, ids, y)
	if err != nil {
		return err
	}
	wb, k, err := acc.weightBuffer("w", w, weightKernels{acc.embedding, acc.embeddingF16, acc.embeddingBF16, acc.embeddingF8, acc.embeddingQ})
	if err != nil {
		return err
	}
	bufs = []*buffer{wb, bufs[0], bufs[1]}
	vocabSize, dim, n, err := tensor.EmbeddingShapes("w", w, ids, "y", y)
	if err != nil {
		return err
	}
	if n*dim == 0 {
		return nil
	}
	return acc.run(k, elementwiseGrid(n*dim), bufs,
		[]uint32{uint32(n * dim), uint32(vocabSize), uint32(dim)}, false)
}

// EmbeddingBackpropDjdw adds each token's output gradient into its row of
// djdw.  See toolbox.Accelerator.
func (acc *Accelerator) EmbeddingBackpropDjdw(ids, djdy, djdw tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"ids", "djdy", "djdw"}, ids, djdy, djdw)
	if err != nil {
		return err
	}
	vocabSize, dim, n, err := tensor.EmbeddingShapes("djdw", djdw, ids, "djdy", djdy)
	if err != nil {
		return err
	}
	if n*dim == 0 || vocabSize == 0 {
		return nil
	}
	return acc.run(acc.embeddingDjdw, elementwiseGrid(dim), bufs,
		[]uint32{uint32(n), uint32(dim), uint32(vocabSize)}, false)
}

// GatedDeltaRule computes the gated delta rule.  See toolbox.Accelerator.
func (acc *Accelerator) GatedDeltaRule(q, k, v, g, beta, s, y tensor.Tensor) error {
	names, ts, kern := []string{"q", "k", "v", "g", "beta", "y"}, []tensor.Tensor{q, k, v, g, beta, y}, acc.deltaRule
	if s != nil {
		names, ts, kern = append(names, "s"), append(ts, s), acc.deltaRuleState
	}
	bufs, err := acc.buffers(names, ts...)
	if err != nil {
		return err
	}
	T, Hk, Hv, Dk, Dv, err := tensor.DeltaRuleShapes(q, k, v, g, beta, s, y)
	if err != nil {
		return err
	}
	if Dk > wgpuops.MaxDeltaRuleDk {
		return fmt.Errorf("the keys have %d features, more than %d", Dk, wgpuops.MaxDeltaRuleDk)
	}
	if T == 0 || Dv == 0 {
		return nil
	}
	params := []uint32{uint32(T), uint32(Hk), uint32(Hv), uint32(Dk), uint32(Dv)}
	return acc.run(kern, grid{uint32(ceilDiv(Dv, wgpuops.DeltaRuleColumns)), uint32(Hv), 1}, bufs, params, false)
}

// LSTM computes an LSTM layer's recurrence.  See toolbox.Accelerator.
func (acc *Accelerator) LSTM(z, w, y tensor.Tensor, reverse bool) error {
	bufs, err := acc.buffers([]string{"z", "w", "y"}, z, w, y)
	if err != nil {
		return err
	}
	n, T, H, err := tensor.CheckLSTM(z.Shape(), w.Shape(), y.Shape())
	if err != nil {
		return err
	}
	if n == 0 || T == 0 || H == 0 {
		return nil
	}
	params := []uint32{uint32(n), uint32(T), uint32(H), 0}
	if reverse {
		params[3] = 1
	}
	// One workgroup per sequence, up to a limit: each takes every nth.
	return acc.run(acc.lstm, grid{uint32(min(n, wgpuops.RowKernelMaxWorkgroups)), 1, 1}, bufs, params, false)
}
