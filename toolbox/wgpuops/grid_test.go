package wgpuops

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

// TestFoldedGrids pretends the device allows only 5 workgroups per dispatch
// dimension, so that small problems exercise the same paths as huge ones:
// every tiled kernel has its row tiles folded over the y and z dimensions
// (with overshoot), and the conv djdw kernel has its splits capped.  The
// results must still match simdops.
func TestFoldedGrids(t *testing.T) {
	acc := newTestAccelerator(t)
	acc.limits.MaxComputeWorkgroupsPerDimension = 5
	var cpu simdops.Accelerator
	r := rand.New(rand.NewPCG(21, 22))

	compare := func(name string, gpu, cpu *array.AF32) {
		t.Helper()
		for i := range cpu.V {
			if math.Abs(float64(gpu.V[i]-cpu.V[i])) > 1e-4 {
				t.Fatalf("%s.V[%d]: gpu %v, cpu %v", name, i, gpu.V[i], cpu.V[i])
			}
		}
	}
	check := func(name string, out *array.AF32, gpuOp, cpuOp func(out *array.AF32) error) {
		t.Helper()
		gpuOut, cpuOut := array.AF32CopyShape(out), array.AF32CopyShape(out)
		if err := gpuOp(gpuOut); err != nil {
			t.Fatalf("gpu %s: %v", name, err)
		}
		if err := cpuOp(cpuOut); err != nil {
			t.Fatalf("cpu %s: %v", name, err)
		}
		compare(name, gpuOut, cpuOut)
	}

	// Dense: 300 rows is 19 row tiles, folded to 5x4.
	const batchSize, inputSize, outputSize = 300, 40, 37
	x := randAF32(r, batchSize, inputSize)
	w := randAF32(r, outputSize, inputSize)
	b := randAF32(r, outputSize)
	djda := randAF32(r, batchSize, outputSize)
	check("Dense", array.MakeAF32(batchSize, outputSize),
		func(a *array.AF32) error { return acc.Dense(w, x, b, a) },
		func(a *array.AF32) error { return cpu.Dense(w, x, b, a) })
	check("BackpropDjdw", array.MakeAF32(outputSize, inputSize),
		func(o *array.AF32) error { return acc.BackpropDjdw(x, djda, nil, o) },
		func(o *array.AF32) error { return cpu.BackpropDjdw(x, djda, nil, o) })
	check("BackpropDjdx", array.MakeAF32(batchSize, inputSize),
		func(o *array.AF32) error { return acc.BackpropDjdx(djda, nil, w, o) },
		func(o *array.AF32) error { return cpu.BackpropDjdx(djda, nil, w, o) })

	// Conv: 288 output (and input) pixels is 18 row tiles, folded to 5x4.
	// djdw has 2 k tiles, so only 2 splits fit in the x dimension.
	p := conv.Same(3, 3)
	cx := randAF32(r, 2, 12, 12, 3)
	cw := randAF32(r, 20, 3, 3, 3)
	cb := randAF32(r, 20)
	g, err := conv.NewGeometry("x", cx, "w", cw, p)
	if err != nil {
		t.Fatal(err)
	}
	if got := ceilDiv(g.N*g.OH*g.OW, tileSize); got <= 5 {
		t.Fatalf("test needs more than 5 row tiles to fold, has %d", got)
	}
	djdy := randAF32(r, g.OutputShape()...)
	check("Conv2D", array.MakeAF32(g.OutputShape()...),
		func(y *array.AF32) error { return acc.Conv2D(cw, cx, cb, y, p) },
		func(y *array.AF32) error { return cpu.Conv2D(cw, cx, cb, y, p) })
	check("Conv2DBackpropDjdw", array.AF32CopyShape(cw),
		func(o *array.AF32) error { return acc.Conv2DBackpropDjdw(cx, djdy, o, p) },
		func(o *array.AF32) error { return cpu.Conv2DBackpropDjdw(cx, djdy, o, p) })
	check("Conv2DBackpropDjdx", array.AF32CopyShape(cx),
		func(o *array.AF32) error { return acc.Conv2DBackpropDjdx(djdy, cw, o, p) },
		func(o *array.AF32) error { return cpu.Conv2DBackpropDjdx(djdy, cw, o, p) })

	// Beyond 5x5 row tiles, the fold itself runs out of room.
	big := array.MakeAF32(26*tileSize, inputSize)
	if err := acc.Dense(w, big, b, array.MakeAF32(26*tileSize, outputSize)); err == nil {
		t.Errorf("Dense with 26 row tiles and a 5-workgroup limit: got nil error")
	}
}

func TestDjdwSplits(t *testing.T) {
	for _, c := range []struct {
		m, tilesX, tilesY, maxX int
	}{
		{1, 1, 1, 65535},
		{401408, 1, 1, 65535}, // mnist conv1: 2048x14x14 pixels, 16x9 djdw
		{100352, 9, 2, 65535}, // mnist conv2
		{2185, 1, 1, 65535},
		{1000, 2, 1, 5},
		{1000, 5, 1, 5},
		{1000, 64, 64, 65535},
	} {
		splits, splitRows := djdwSplits(c.m, c.tilesX, c.tilesY, c.maxX)
		if splits < 1 || splitRows%tileSize != 0 || splits*splitRows < c.m || (splits-1)*splitRows >= c.m {
			t.Errorf("djdwSplits(%+v) = (%d, %d): splits don't tile m with each nonempty", c, splits, splitRows)
		}
		if splits*c.tilesX > c.maxX {
			t.Errorf("djdwSplits(%+v) = (%d, %d): %d workgroups in x exceeds %d", c, splits, splitRows, splits*c.tilesX, c.maxX)
		}
		t.Logf("djdwSplits(%+v) = (%d, %d)", c, splits, splitRows)
	}
}
