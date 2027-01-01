//go:build darwin && arm64

package mtlops

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// broadcast runs one of the broadcast elementwise kernels, with bindings
// (a, b, out), where b is broadcast over a and out has a's shape.
func (acc *Accelerator) broadcast(k *kernel, a, b, out tensor.Tensor, outName string) error {
	bufs, err := acc.buffers([]string{"a", "b", outName}, a, b, out)
	if err != nil {
		return err
	}
	if err := tensor.CheckSuffix("b", b, "a", a.Shape()); err != nil {
		return err
	}
	if err := tensor.CheckShape(outName, out, a.Shape()...); err != nil {
		return err
	}
	n, nb := bufs[0].n, bufs[1].n
	if n == 0 {
		return nil
	}
	return acc.run(k, elementwiseGrid(n), bufs, []uint32{uint32(n), uint32(nb)}, false)
}

// Add computes y = a + b elementwise, broadcasting b.
func (acc *Accelerator) Add(a, b, y tensor.Tensor) error {
	if err := tensor.CheckSuffix("b", b, "a", a.Shape()); err != nil {
		return err
	}
	if tensor.Size(a.Shape()) == tensor.Size(b.Shape()) {
		bufs, err := acc.buffers([]string{"a", "b", "y"}, a, b, y)
		if err != nil {
			return err
		}
		if err := tensor.CheckShape("y", y, a.Shape()...); err != nil {
			return err
		}
		if bufs[0].n == 0 {
			return nil
		}
		return acc.run(acc.add, elementwiseGrid(bufs[0].n), bufs, []uint32{uint32(bufs[0].n)}, false)
	}
	return acc.broadcast(acc.addBroadcast, a, b, y, "y")
}

// Mul computes y = a * b elementwise, broadcasting b.
func (acc *Accelerator) Mul(a, b, y tensor.Tensor) error {
	return acc.broadcast(acc.mul, a, b, y, "y")
}

// MulAddInto computes dst += a * b elementwise, broadcasting b.
func (acc *Accelerator) MulAddInto(a, b, dst tensor.Tensor) error {
	return acc.broadcast(acc.mulAddInto, a, b, dst, "dst")
}

// MulSumInto adds the products a * b, summed over the leading dimensions
// that dst lacks, into dst.  See toolbox.Accelerator.
func (acc *Accelerator) MulSumInto(a, b, dst tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"a", "b", "dst"}, a, b, dst)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, a.Shape()...); err != nil {
		return err
	}
	if err := tensor.CheckSuffix("dst", dst, "a", a.Shape()); err != nil {
		return err
	}
	return acc.splitColumnSum(acc.colSumProductPartial, bufs[:2], bufs[2])
}

// Activation computes y = f(x) elementwise.
func (acc *Accelerator) Activation(f act.Activation, x, y tensor.Tensor) error {
	if err := f.Check(); err != nil {
		return err
	}
	return acc.elementwise(acc.activation, []string{"x", "y"}, []tensor.Tensor{x, y}, []uint32{uint32(f)})
}

// ActivationBackprop computes djdx += djdy * f'(x) elementwise.
func (acc *Accelerator) ActivationBackprop(f act.Activation, x, djdy, djdx tensor.Tensor) error {
	if err := f.Check(); err != nil {
		return err
	}
	return acc.elementwise(acc.activationBackprop, []string{"x", "djdy", "djdx"}, []tensor.Tensor{x, djdy, djdx}, []uint32{uint32(f)})
}

// matmulMinTiles is the fewest of the matmul kernel's tiles of output for
// which matmulKernel picks it, rather than matmul_small: with
// fewer, some of the GPU's cores go idle.  On an M5 Pro (16 cores),
// matmul_small is faster for 8 or 16, and matmul for 32 or more.
const matmulMinTiles = 32

// matmulKernel returns the kernel for a batch of products of M x N, and the
// edge length of its tiles of output.
func (acc *Accelerator) matmulKernel(M, N, batch int) (*kernel, int) {
	if ceilDiv(M, bigTileSize)*ceilDiv(N, bigTileSize)*batch < matmulMinTiles {
		return acc.matmulSmall, tileSize
	}
	return acc.matmul, bigTileSize
}

// MatMul computes a batched matrix product.  See package matmul.
func (acc *Accelerator) MatMul(a, b, y tensor.Tensor, p matmul.Params) error {
	bufs, err := acc.buffers([]string{"a", "b", "y"}, a, b, y)
	if err != nil {
		return err
	}
	g, err := matmul.NewGeometry("a", a.Shape(), "b", b.Shape(), "y", y.Shape(), p)
	if err != nil {
		return err
	}
	if g.Batch*g.M*g.N == 0 {
		return nil
	}
	if acc.useCoop(g.M) && !p.TransA && !p.Accumulate {
		return acc.matMulCoop(a, b, bufs[2], g)
	}
	k, tile := acc.matmulKernel(g.M, g.N, g.Batch)
	wgX, wgY := ceilDiv(g.N, tile), ceilDiv(g.M, tile)
	if !p.TransA && !p.Accumulate {
		switch {
		case g.M <= matmulRowsMax && p.TransB:
			k, wgX, wgY = acc.matmulRowsTransB, ceilDiv(g.N, matmulRowsTransBCols), 1
		case g.M <= matmulRowsMax:
			k, wgX, wgY = acc.matmulRows, ceilDiv(g.N, matmulRowsCols), 1
		case g.M <= matmulBlocksMax && g.M%8 == 0 && g.N%8 == 0 && g.K%8 == 0 && p.TransB:
			k, wgX, wgY = acc.matmulBlocksTransB, ceilDiv(g.N, matmulBlocksCols*256/simdWidth), 1
		case g.M <= matmulBlocksMax && g.M%8 == 0 && g.N%8 == 0 && g.K%8 == 0:
			k, wgX, wgY = acc.matmulBlocks, ceilDiv(g.N, matmulBlocksCols), 1
		}
	}
	if err := acc.checkTiles("matmul", wgX, wgY, g.Batch); err != nil {
		return err
	}
	var flags uint32
	if p.TransA {
		flags |= 1
	}
	if p.TransB {
		flags |= 2
	}
	if p.Accumulate {
		flags |= 4
	}
	return acc.run(k, grid{uint32(wgX), uint32(wgY), uint32(g.Batch)}, bufs,
		[]uint32{uint32(g.M), uint32(g.K), uint32(g.N), flags, math.Float32bits(p.EffectiveScale()),
			uint32(g.M * g.K), 0, uint32(g.M * g.N), 0}, false)
}

// Permute rearranges the axes of x into y.  See toolbox.Accelerator.
func (acc *Accelerator) Permute(x, y tensor.Tensor, perm []int, accumulate bool) error {
	bufs, err := acc.buffers([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	outShape, err := tensor.PermuteShape(x.Shape(), perm)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("y", y, outShape...); err != nil {
		return err
	}
	n := bufs[1].n
	if n == 0 {
		return nil
	}
	// Params: n, rank, accumulate, pad, shape[8], stride[8].
	params := make([]uint32, 4+2*tensor.MaxPermuteRank)
	params[0], params[1] = uint32(n), uint32(len(perm))
	if accumulate {
		params[2] = 1
	}
	xStrides := tensor.Strides(x.Shape())
	for d, p := range perm {
		params[4+d] = uint32(outShape[d])
		params[4+tensor.MaxPermuteRank+d] = uint32(xStrides[p])
	}
	return acc.run(acc.permute, elementwiseGrid(n), bufs, params, false)
}

// rowKernel runs one of the last-axis kernels over tensors ts, which must
// all have the same shape, of rank at least 1.
func (acc *Accelerator) rowKernel(k *kernel, names []string, ts []tensor.Tensor, eps float32, center bool) error {
	bufs, err := acc.buffers(names, ts...)
	if err != nil {
		return err
	}
	for i := 1; i < len(ts); i++ {
		if err := tensor.CheckShape(names[i], ts[i], ts[0].Shape()...); err != nil {
			return err
		}
	}
	s := ts[0].Shape()
	if len(s) == 0 {
		return fmt.Errorf("%s must have rank at least 1", names[0])
	}
	return acc.runRows(k, bufs, s[len(s)-1], bufs[0].n, eps, center)
}

// runRows runs one of the last-axis kernels over size elements in rows of
// n, with bindings bufs.
func (acc *Accelerator) runRows(k *kernel, bufs []*buffer, n, size int, eps float32, center bool) error {
	if n == 0 || size == 0 {
		return nil
	}
	rows := size / n
	var c uint32
	if center {
		c = 1
	}
	return acc.run(k, grid{uint32(min(rows, rowsMaxGroups)), 1, 1}, bufs,
		[]uint32{uint32(rows), uint32(n), math.Float32bits(eps), c}, false)
}

// Softmax computes y = softmax(x) over the last axis.
func (acc *Accelerator) Softmax(x, y tensor.Tensor) error {
	return acc.rowKernel(acc.softmax, []string{"x", "y"}, []tensor.Tensor{x, y}, 0, false)
}

// SoftmaxBackprop adds the gradient with respect to a Softmax's input into
// djdx.  See toolbox.Accelerator.
func (acc *Accelerator) SoftmaxBackprop(y, djdy, djdx tensor.Tensor) error {
	return acc.rowKernel(acc.softmaxBackprop, []string{"y", "djdy", "djdx"}, []tensor.Tensor{y, djdy, djdx}, 0, false)
}

// Normalize applies LayerNorm (center) or RMSNorm over the last axis,
// without an affine transform.  See toolbox.Accelerator.
func (acc *Accelerator) Normalize(x, y tensor.Tensor, eps float32, center bool) error {
	return acc.rowKernel(acc.normalize, []string{"x", "y"}, []tensor.Tensor{x, y}, eps, center)
}

// NormalizeMul computes y = Normalize(x) * w, with w a vector along x's
// last axis, in one dispatch.  See autograd.Inferrer, which uses it for
// RMSNorm and LayerNorm's scale.
func (acc *Accelerator) NormalizeMul(x, w, y tensor.Tensor, eps float32, center bool) error {
	bufs, err := acc.buffers([]string{"x", "w", "y"}, x, w, y)
	if err != nil {
		return err
	}
	s := x.Shape()
	if len(s) == 0 {
		return fmt.Errorf("x must have rank at least 1")
	}
	if err := tensor.CheckShape("y", y, s...); err != nil {
		return err
	}
	n := s[len(s)-1]
	if tensor.Size(w.Shape()) != n {
		return fmt.Errorf("w has shape %v, want %d elements, as x's last axis", w.Shape(), n)
	}
	return acc.runRows(acc.normalizeMul, bufs, n, bufs[0].n, eps, center)
}

// NormalizeBackprop adds the gradient with respect to a Normalize's input
// into djdx.  See toolbox.Accelerator.
func (acc *Accelerator) NormalizeBackprop(x, djdy, djdx tensor.Tensor, eps float32, center bool) error {
	return acc.rowKernel(acc.normalizeBackprop, []string{"x", "djdy", "djdx"}, []tensor.Tensor{x, djdy, djdx}, eps, center)
}

// maxScores is about how many attention scores are computed at once, which
// bounds Attention's working memory.  (It's only a variable for tests.)
var maxScores = 1 << 26

// Attention computes scaled dot-product attention, a chunk of queries at a
// time.  See toolbox.Accelerator.
func (acc *Accelerator) Attention(q, k, v, y tensor.Tensor, scale float32) error {
	bufs, err := acc.buffers([]string{"q", "k", "v", "y"}, q, k, v, y)
	if err != nil {
		return err
	}
	g, err := matmul.NewAttentionGeometry(q.Shape(), k.Shape(), v.Shape(), y.Shape())
	if err != nil {
		return err
	}
	qb, kb, vb, yb := bufs[0], bufs[1], bufs[2], bufs[3]
	for i, name := range []string{"q", "k", "v"} {
		if bufs[i].id == yb.id {
			return fmt.Errorf("y must not be the same tensor as %s", name)
		}
	}
	if yb.n == 0 {
		return nil
	}
	// Whole tiles of queries, except in the last chunk.
	most := min(maxScores, int(acc.maxBinding/4))
	chunk := max(most/(g.Batch*g.Tk)/coopTileM, 1) * coopTileM
	chunk = min(chunk, g.Tq)
	coop := acc.useCoop(g.Tq)
	// The kernels' smallest tiles bound the grid; see matmulKernel.
	tile, softmax := tileSize, acc.softmax
	probStride, probWords := g.Tk, g.Tk // per row
	if coop {
		tile, softmax = min(coopTileM, coopTileN), acc.coop.softmax
		probWords = 4 * ceilDiv(g.Tk, 8)
		probStride = 2 * probWords
		for i, o := range []struct {
			name string
			t    tensor.Tensor
			b    **buffer
		}{{"q", q, &qb}, {"k", k, &kb}, {"v", v, &vb}} {
			if *o.b, err = acc.bf16Operand(i, o.name, o.t); err != nil {
				return err
			}
		}
	}
	if err := acc.checkTiles("attention", ceilDiv(max(g.Tk, g.D), tile), ceilDiv(chunk, tile), g.Batch); err != nil {
		return err
	}
	scores, err := acc.grow(&acc.scores, "attention scores", g.Batch*chunk*g.Tk)
	if err != nil {
		return err
	}
	probs, err := acc.grow(&acc.probs, "attention probabilities", g.Batch*chunk*probWords)
	if err != nil {
		return err
	}
	// product computes y = scale * a b for matrices (M, K) and (K, N), with b
	// transposed if transB.  aBatch, aStart, yBatch and yStart are as in the
	// kernels, and aStride is the length of a's rows.
	product := func(a, b, y *buffer, M, K, N int, transB bool, scale float32, aBatch, aStart, aStride, yBatch, yStart int) error {
		kern, t := acc.matmulKernel(M, N, g.Batch)
		tm, tn := t, t
		if coop {
			tm, tn = coopTileM, coopTileN
		}
		gr := grid{uint32(ceilDiv(N, tn)), uint32(ceilDiv(M, tm)), uint32(g.Batch)}
		params := []uint32{uint32(M), uint32(K), uint32(N)}
		if coop {
			kern = acc.coop.matmul
			if transB {
				kern = acc.coop.matmulTransB
			}
			params = append(params, math.Float32bits(scale), uint32(aBatch), uint32(aStart), uint32(aStride))
		} else {
			var flags uint32
			if transB {
				flags = 2
			}
			params = append(params, flags, math.Float32bits(scale), uint32(aBatch), uint32(aStart))
		}
		return acc.run(kern, gr, []*buffer{a, b, y}, append(params, uint32(yBatch), uint32(yStart)), false)
	}
	for start := 0; start < g.Tq; start += chunk {
		n := min(chunk, g.Tq-start)
		if err := product(qb, kb, scores, n, g.D, g.Tk, true, scale, g.Tq*g.D, start*g.D, g.D, n*g.Tk, 0); err != nil {
			return err
		}
		rows := g.Batch * n
		if err := acc.run(softmax, grid{uint32(min(rows, rowsMaxGroups)), 1, 1}, []*buffer{scores, probs},
			[]uint32{uint32(rows), uint32(g.Tk)}, false); err != nil {
			return err
		}
		if err := product(probs, vb, yb, n, g.Tk, g.D, false, 1, n*probStride, 0, probStride, g.Tq*g.D, start*g.D); err != nil {
			return err
		}
	}
	return nil
}

// checkTiles verifies that a grid fits the device's limits.
func (acc *Accelerator) checkTiles(label string, x, y, z int) error {
	if max(x, y, z) > acc.maxWorkgroups {
		return fmt.Errorf("%s dispatch of %dx%dx%d workgroups exceeds device limit of %d per dimension", label, x, y, z, acc.maxWorkgroups)
	}
	return nil
}
