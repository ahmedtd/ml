package wgpuops

import (
	"math/rand/v2"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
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
