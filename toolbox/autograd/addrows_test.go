package autograd

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
)

// TestAddRows runs a graph that adds rows to a state and multiplies by it,
// repeatedly, as a language model's attention does with its cache.
func TestAddRows(t *testing.T) {
	const heads, size, D, steps = 2, 40, 8, 5
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			random := func(shape ...int) *array.AF32 {
				a := array.MakeAF32(shape...)
				for i := range a.V {
					a.V[i] = r.Float32()*2 - 1
				}
				return a
			}
			state := Zeros(1, heads, size, D)
			ids, in, q := Zeros(1, heads, 1), Zeros(1, heads, 1, D), Concrete(random(1, heads, 3, D))
			// The rows are an intermediate value, whose tensor is recycled.
			y := MatMul(q, AddRows(state, ids, Add(in, in)), matmul.Params{TransB: true, Scale: 1})
			inf := NewInferrer(acc)
			defer inf.Close()
			defer Release(state, ids, in, q, y)
			want := array.MakeAF32(1, heads, size, D)
			for step := range steps {
				a, at := random(1, heads, 1, D), array.MakeAF32(1, heads, 1)
				for h := range heads {
					at.V[h] = float32(h*size + 7*step)
					for d := range D {
						want.V[(h*size+7*step)*D+d] = 2 * a.V[h*D+d]
					}
				}
				if err := in.Set(acc, a); err != nil {
					t.Fatal(err)
				}
				if err := ids.Set(acc, at); err != nil {
					t.Fatal(err)
				}
				if err := inf.Infer([]*Value{y}); err != nil {
					t.Fatal(err)
				}
				got := array.MakeAF32(state.Shape...)
				if err := state.Get(got); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got.V, want.V) {
					t.Fatalf("step %d: wrong state", step)
				}
				// The product sees this step's rows.
				out := array.MakeAF32(y.Shape...)
				if err := y.Get(out); err != nil {
					t.Fatal(err)
				}
				for h := range heads {
					for i := range 3 {
						for j := range size {
							var sum float32
							for d := range D {
								sum += q.Init.V[(h*3+i)*D+d] * want.V[(h*size+j)*D+d]
							}
							if e := out.V[(h*3+i)*size+j] - sum; e > 1e-5 || e < -1e-5 {
								t.Fatalf("step %d: y[%d, %d, %d] is off by %g", step, h, i, j, e)
							}
						}
					}
				}
			}
			z := AddRows(state, ids, in)
			if err := inf.Infer([]*Value{z}); err == nil {
				t.Error("Infer of an AddRows root succeeded")
			}
			if err := ForwardEvaluate(acc, []*Value{z}); err == nil {
				t.Error("ForwardEvaluate of AddRows succeeded")
			}
			Release(z)
		})
	}
}
