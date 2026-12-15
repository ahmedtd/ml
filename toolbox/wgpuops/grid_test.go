package wgpuops

import (
	"math/rand/v2"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestFoldedGrids pretends the device allows only 5 workgroups per dispatch
// dimension, so that small problems exercise the same paths as huge ones:
// every tiled kernel has its row tiles folded over the y and z dimensions
// (with overshoot), and the split sums have their splits capped.  The
// results must still match simdops.
func TestFoldedGrids(t *testing.T) {
	acc := newTestAccelerator(t)
	acc.limits.MaxComputeWorkgroupsPerDimension = 5
	var cpu simdops.Accelerator
	gat, cat := accTester{t, acc}, accTester{t, cpu}
	r := rand.New(rand.NewPCG(21, 22))

	// check runs op on both accelerators, with inputs uploaded to each, and
	// compares the outputs (which start from the same random values, since
	// the gradient ops add into them).
	check := func(name string, inputs []*array.AF32, out *array.AF32, op func(acc accTester, in []tensor.Tensor, out tensor.Tensor) error) {
		t.Helper()
		var results []*array.AF32
		for _, at := range []accTester{gat, cat} {
			var in []tensor.Tensor
			for _, a := range inputs {
				in = append(in, at.up(a))
			}
			o := at.up(out)
			if err := op(at, in, o); err != nil {
				t.Fatalf("%T %s: %v", at.acc, name, err)
			}
			results = append(results, at.down(o))
		}
		compare(t, name, results[0], results[1], 1e-4)
	}

	// Dense: 300 rows is 3 of denseBigWGSL's row tiles; the gradients'
	// kernels have 16-row tiles, so it's 19, folded to 5x4.
	const batchSize, inputSize, outputSize = 300, 40, 37
	x := randAF32(r, batchSize, inputSize)
	w := randAF32(r, outputSize, inputSize)
	b := randAF32(r, outputSize)
	djdy := randAF32(r, batchSize, outputSize)
	check("Dense", []*array.AF32{w, x, b}, randAF32(r, batchSize, outputSize),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error {
			return at.acc.Dense(in[0], in[1], in[2], o)
		})
	// With 128-row tiles, 700 rows is 6 row tiles, folded to 5x2.
	const bigBatch = 700
	if got := ceilDiv(bigBatch, denseBigRows); got <= 5 {
		t.Fatalf("test needs more than 5 of denseBigWGSL's row tiles to fold, has %d", got)
	}
	check("Dense (folded)", []*array.AF32{w, randAF32(r, bigBatch, inputSize), b}, randAF32(r, bigBatch, outputSize),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error {
			return at.acc.Dense(in[0], in[1], in[2], o)
		})
	check("BackpropDjdw", []*array.AF32{x, djdy}, randAF32(r, outputSize, inputSize),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error {
			return at.acc.BackpropDjdw(in[0], in[1], o)
		})
	check("BackpropDjdb", []*array.AF32{djdy}, randAF32(r, outputSize),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error { return at.acc.BackpropDjdb(in[0], o) })
	check("BackpropDjdx", []*array.AF32{djdy, w}, randAF32(r, batchSize, inputSize),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error {
			return at.acc.BackpropDjdx(in[0], in[1], o)
		})

	// Conv: 288 output (and input) pixels is 18 row tiles, folded to 5x4.
	// djdw has 2 k tiles, so only 2 splits fit in the x dimension.
	p := conv.Same(3, 3)
	cx := randAF32(r, 2, 12, 12, 3)
	cw := randAF32(r, 20, 3, 3, 3)
	cb := randAF32(r, 20)
	g, err := conv.NewGeometry("x", cx.Shape, "w", cw.Shape, p)
	if err != nil {
		t.Fatal(err)
	}
	if got := ceilDiv(g.N*g.OH*g.OW, tileSize); got <= 5 {
		t.Fatalf("test needs more than 5 row tiles to fold, has %d", got)
	}
	cdjdy := randAF32(r, g.OutputShape()...)
	check("Conv2D", []*array.AF32{cw, cx, cb}, randAF32(r, g.OutputShape()...),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error {
			return at.acc.Conv2D(in[0], in[1], in[2], o, p)
		})
	check("Conv2DBackpropDjdw", []*array.AF32{cx, cdjdy}, randAF32(r, cw.Shape...),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error {
			return at.acc.Conv2DBackpropDjdw(in[0], in[1], o, p)
		})
	check("Conv2DBackpropDjdx", []*array.AF32{cdjdy, cw}, randAF32(r, cx.Shape...),
		func(at accTester, in []tensor.Tensor, o tensor.Tensor) error {
			return at.acc.Conv2DBackpropDjdx(in[0], in[1], o, p)
		})

	// Beyond 5x5 row tiles, the fold itself runs out of room.
	big := gat.zeros(26*denseBigRows, inputSize)
	if err := acc.Dense(gat.up(w), big, gat.up(b), gat.zeros(26*denseBigRows, outputSize)); err == nil {
		t.Errorf("Dense with 26 row tiles and a 5-workgroup limit: got nil error")
	}
}

func TestSumSplits(t *testing.T) {
	for _, c := range []struct {
		m, tiles, maxSplits int
	}{
		{0, 1, 65535},
		{1, 1, 65535},
		{401408, 1, 65535}, // mnist conv1 djdw and djdb: 2048x14x14 pixels
		{100352, 18, 7281}, // mnist conv2 djdw: 9x2 tiles
		{2185, 1, 65535},
		{1000, 2, 2},
		{1000, 1, 1},
		{1000, 4096, 65535},
	} {
		splits, splitRows := sumSplits(c.m, c.tiles, c.maxSplits)
		if splits < 1 || splitRows < tileSize || splitRows%tileSize != 0 || splits*splitRows < c.m || (c.m > 0 && (splits-1)*splitRows >= c.m) {
			t.Errorf("sumSplits(%+v) = (%d, %d): splits don't tile m with each nonempty", c, splits, splitRows)
		}
		if splits > c.maxSplits {
			t.Errorf("sumSplits(%+v) = (%d, %d): more than %d splits", c, splits, splitRows, c.maxSplits)
		}
	}
}

// TestTallDjdb checks BackpropDjdb on the shape of a conv layer's bias
// gradient: few columns, and enough rows to need many splits.
func TestTallDjdb(t *testing.T) {
	acc := newTestAccelerator(t)
	var cpu simdops.Accelerator
	gat, cat := accTester{t, acc}, accTester{t, cpu}
	r := rand.New(rand.NewPCG(31, 32))
	djdy := randAF32(r, 100003, 3)

	gOut, cOut := gat.zeros(3), cat.zeros(3)
	if err := acc.BackpropDjdb(gat.up(djdy), gOut); err != nil {
		t.Fatalf("BackpropDjdb: %v", err)
	}
	if err := cpu.BackpropDjdb(cat.up(djdy), cOut); err != nil {
		t.Fatalf("simdops.BackpropDjdb: %v", err)
	}
	// The two sum ~1e5 terms in different orders.
	compare(t, "djdb", gat.down(gOut), cat.down(cOut), 0.05)
}

// TestLargeEmbedding checks the embedding kernels at a size where the
// forward pass grid-strides and the backward pass spans several workgroups
// of columns, with heavily repeated IDs (as for common tokens).
func TestLargeEmbedding(t *testing.T) {
	acc := newTestAccelerator(t)
	var cpu simdops.Accelerator
	gat, cat := accTester{t, acc}, accTester{t, cpu}
	r := rand.New(rand.NewPCG(41, 42))
	const vocabSize, dim, n = 5000, 300, 20000
	w := randAF32(r, vocabSize, dim)
	ids := array.MakeAF32(4, n/4)
	for i := range ids.V {
		// Mostly a few hundred common tokens, plus some from the whole
		// vocabulary.
		if r.IntN(10) == 0 {
			ids.V[i] = float32(r.IntN(vocabSize))
		} else {
			ids.V[i] = float32(r.IntN(300))
		}
	}
	djdy := randAF32(r, 4, n/4, dim)

	gIDs, cIDs := gat.up(ids), cat.up(ids)
	gY, cY := gat.zeros(4, n/4, dim), cat.zeros(4, n/4, dim)
	if err := acc.Embedding(gat.up(w), gIDs, gY); err != nil {
		t.Fatalf("Embedding: %v", err)
	}
	if err := cpu.Embedding(cat.up(w), cIDs, cY); err != nil {
		t.Fatalf("simdops.Embedding: %v", err)
	}
	compare(t, "y", gat.down(gY), cat.down(cY), 0)

	gDjdw, cDjdw := gat.zeros(vocabSize, dim), cat.zeros(vocabSize, dim)
	if err := acc.EmbeddingBackpropDjdw(gIDs, gat.up(djdy), gDjdw); err != nil {
		t.Fatalf("EmbeddingBackpropDjdw: %v", err)
	}
	if err := cpu.EmbeddingBackpropDjdw(cIDs, cat.up(djdy), cDjdw); err != nil {
		t.Fatalf("simdops.EmbeddingBackpropDjdw: %v", err)
	}
	// Both sum each row's tokens in order, so only fused multiply-adds and
	// the like could make them differ.
	compare(t, "djdw", gat.down(gDjdw), cat.down(cDjdw), 1e-4)
}
