package wgpuops

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

// TestInferrerReusesSetup checks that running a graph again with an
// autograd.Inferrer gives each node the same tensor as before, so that no
// new GPU objects are made: if the pooled tensors were handed out in another
// order, the cache would grow at every run.
func TestInferrerReusesSetup(t *testing.T) {
	acc := newTestAccelerator(t)
	for seed := range uint64(5) {
		r := rand.New(rand.NewPCG(seed, 2))
		in := array.MakeAF32(64)
		for i := range in.V {
			in.V[i] = r.Float32()
		}
		// A random graph of many nodes of one size, whose tensors are
		// released in a different order from the one they were taken in.
		vs := []*autograd.Value{autograd.Concrete(in)}
		for i := range 40 {
			a, b := vs[r.IntN(len(vs))], vs[len(vs)-1-r.IntN(min(len(vs), 3))]
			if i%2 == 0 {
				vs = append(vs, autograd.Mul(a, b))
			} else {
				vs = append(vs, autograd.Add(a, b))
			}
		}
		root := autograd.Add(vs[len(vs)-1], vs[len(vs)/2])
		inf := autograd.NewInferrer(acc)
		var sizes []int
		for range 6 {
			if err := inf.Infer([]*autograd.Value{root}); err != nil {
				t.Fatal(err)
			}
			sizes = append(sizes, len(acc.cache))
		}
		for i := 1; i < len(sizes); i++ {
			if sizes[i] != sizes[0] {
				t.Errorf("seed %d: cache entries after each run: %v", seed, sizes)
				break
			}
		}
		inf.Close()
		autograd.Release(root)
	}
}

// TestInferrerFusesNormalizeMul checks that autograd.Inferrer computes
// Mul(Normalize(x), w) with NormalizeMul where it can, and gets the same
// values as the CPU, where nothing is fused.
func TestInferrerFusesNormalizeMul(t *testing.T) {
	gpu := newTestAccelerator(t)
	r := rand.New(rand.NewPCG(7, 8))
	x, w1, w2 := randAF32(r, 2, 3, 40), randAF32(r, 40), randAF32(r, 40)
	// graph builds, from fresh nodes each time: an RMSNorm, which fuses; a
	// LayerNorm's Normalize with another consumer, which doesn't; and an
	// RMSNorm of the first, which fuses.
	graph := func() (root *autograd.Value, weights []*autograd.Value) {
		clone := func(a *array.AF32) *autograd.Value {
			return autograd.Concrete(&array.AF32{Shape: slices.Clone(a.Shape), V: slices.Clone(a.V)})
		}
		xv, a, b := clone(x), clone(w1), clone(w2)
		h := autograd.RMSNorm(xv, a, 1e-6)
		n := autograd.Normalize(xv, 1e-5, true)
		c := autograd.Add(autograd.Mul(n, b), n)
		return autograd.Add(autograd.Add(h, c), autograd.RMSNorm(h, b, 1e-6)), []*autograd.Value{a, b}
	}
	var results []*array.AF32
	for _, acc := range []toolbox.Accelerator{gpu, simdops.Accelerator{}} {
		root, weights := graph()
		// The weights must be on the accelerator already to be fused.
		if err := autograd.Allocate(acc, weights); err != nil {
			t.Fatal(err)
		}
		inf := autograd.NewInferrer(acc)
		var got *array.AF32
		var entries []int
		for range 3 { // again, with the pooled tensors
			if err := inf.Infer([]*autograd.Value{root}); err != nil {
				t.Fatal(err)
			}
			got = array.MakeAF32(root.Shape...)
			if err := acc.Download(got, root.Y); err != nil {
				t.Fatal(err)
			}
			entries = append(entries, len(gpu.cache))
		}
		if entries[2] != entries[1] {
			t.Errorf("cache entries after each run: %v", entries)
		}
		results = append(results, got)
		if acc == toolbox.Accelerator(gpu) {
			// Before Release evicts them, count the products' GPU objects.
			var fused, muls int
			for k := range gpu.cache {
				switch {
				case strings.HasPrefix(k, "normalize-mul"):
					fused++
				case strings.HasPrefix(k, "mul"):
					muls++
				}
			}
			if fused != 2 || muls != 1 {
				t.Errorf("ran normalize-mul for %d nodes and mul for %d, want 2 and 1", fused, muls)
			}
		}
		inf.Close()
		autograd.Release(append(weights, root)...)
	}
	compare(t, "Infer", results[0], results[1], 1e-5)

}
