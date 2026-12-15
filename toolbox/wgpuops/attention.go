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

// softmaxBF16WGSL is softmaxWGSL with y in bfloat16.  Each of y's rows starts
// on a multiple of 8 elements, so that the products can load 16-byte vectors.
var softmaxBF16WGSL = bf16WGSL + rowKernelWGSL(
	[]string{"read> x: array<f32>", "read_write> y: array<u32>"},
	`        var m = -3.4028234e38;
        for (var i = lid; i < n; i = i + 256u) {
            m = max(m, x[base + i]);
        }
        m = reduceMax(m, lid);
        var s = 0.0;
        for (var i = lid; i < n; i = i + 256u) {
            s = s + exp(x[base + i] - m);
        }
        let inv = 1.0 / reduceSum(s, lid);
        let words = (n + 1u) / 2u;
        let yBase = r * ((n + 7u) / 8u * 4u);
        for (var i = lid; i < words; i = i + 256u) {
            let j = base + 2u * i;
            var hi = 0u;
            if (2u * i + 1u < n) {
                hi = bf16(exp(x[j + 1u] - m) * inv);
            }
            y[yBase + i] = bf16(exp(x[j] - m) * inv) | (hi << 16u);
        }`)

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
	chunk := max(most/(g.Batch*g.Tk)/coopTileSize, 1) * coopTileSize
	chunk = min(chunk, g.Tq)

	coop := acc.useCoop(g.Tq)
	// The WGSL kernels' smallest tiles bound the grid; see matmulKernel.
	tile, softmax := tileSize, acc.softmax
	probStride, probWords := g.Tk, g.Tk // per row
	if coop {
		tile, softmax = coopTileSize, acc.coop.softmax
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
		if coop {
			t = coopTileSize
		}
		gr := grid{uint32(ceilDiv(N, t)), uint32(ceilDiv(M, t)), uint32(g.Batch)}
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
		if err := acc.run(softmax, grid{uint32(min(rows, rowKernelMaxWorkgroups)), 1, 1}, []*buffer{scores, probs},
			[]uint32{uint32(rows), uint32(g.Tk)}, false); err != nil {
			return err
		}
		if err := product(probs, vb, yb, n, g.Tk, g.D, false, 1, n*probStride, 0, probStride, g.Tq*g.D, start*g.D); err != nil {
			return err
		}
	}
	return nil
}
