package wgpuops

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// maxScores is about how many attention scores are computed at once, which
// bounds Attention's working memory: 4 bytes each for the scores, and 4 for
// the probabilities (2 in bfloat16).  Flux has 2 GB of scores for a 1024x1024
// image.  (It's only a variable for tests.)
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
	most := min(maxScores, int(min(acc.limits.MaxStorageBufferBindingSize, acc.limits.MaxBufferSize)/4))
	chunk := max(most/(g.Batch*g.Tk)/tileSize, 1) * tileSize
	chunk = min(chunk, g.Tq)

	// The WGSL kernels' smallest tiles bound the grid; see matmulKernel.
	if err := acc.checkTiles("attention", ceilDiv(max(g.Tk, g.D), tileSize), ceilDiv(chunk, tileSize), g.Batch); err != nil {
		return err
	}
	scores, err := acc.grow(&acc.scores, "attention scores", g.Batch*chunk*g.Tk)
	if err != nil {
		return err
	}
	probs, err := acc.grow(&acc.probs, "attention probabilities", g.Batch*chunk*g.Tk)
	if err != nil {
		return err
	}

	// product computes y = scale * a b for matrices (M, K) and (K, N), with b
	// transposed if transB.  aBatch, aStart, yBatch and yStart are as in the
	// kernels.
	product := func(a, b, y *buffer, M, K, N int, transB bool, scale float32, aBatch, aStart, yBatch, yStart int) error {
		kern, t := acc.matmulKernel(M, N, g.Batch)
		var flags uint32
		if transB {
			flags = 2
		}
		return acc.run(kern, grid{uint32(ceilDiv(N, t)), uint32(ceilDiv(M, t)), uint32(g.Batch)}, []*buffer{a, b, y},
			[]uint32{uint32(M), uint32(K), uint32(N), flags, math.Float32bits(scale), uint32(aBatch), uint32(aStart), uint32(yBatch), uint32(yStart)}, false)
	}
	for start := 0; start < g.Tq; start += chunk {
		n := min(chunk, g.Tq-start)
		if err := product(qb, kb, scores, n, g.D, g.Tk, true, scale, g.Tq*g.D, start*g.D, n*g.Tk, 0); err != nil {
			return err
		}
		rows := g.Batch * n
		if err := acc.run(acc.softmax, grid{uint32(min(rows, rowKernelMaxWorkgroups)), 1, 1}, []*buffer{scores, probs},
			[]uint32{uint32(rows), uint32(g.Tk)}, false); err != nil {
			return err
		}
		if err := product(probs, vb, yb, n, g.Tk, g.D, false, 1, n*g.Tk, 0, g.Tq*g.D, start*g.D); err != nil {
			return err
		}
	}
	return nil
}
