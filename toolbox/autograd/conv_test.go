package autograd

import (
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestConvGradients checks Backpropagate through a small convolutional
// network against central finite differences of the loss
//
//	J = sum_i c[i] * out[i]
//
// for a fixed random c, with respect to every element of the input and of
// every parameter.
func TestConvGradients(t *testing.T) {
	const n, h, w, cin = 2, 6, 6, 2

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			xv := array.MakeAF32(n, h, w, cin)
			for i := range xv.V {
				xv.V[i] = r.Float32()*2 - 1
			}
			x := Concrete(xv)
			x.RequiresGrad = true

			// (2,6,6,2) -> (2,3,3,3) -> (2,2,2,4) -> (2,16) -> (2,5)
			z1, w1, b1 := Conv2DLayer(x, 3, 3, 3, conv.Params{StrideH: 2, StrideW: 2, PadH: 1, PadW: 1}, r)
			z2, w2, b2 := Conv2DLayer(ReLUValue(z1), 2, 2, 4, conv.Unit, r)
			out, wd, bd := DenseLayer(16, 5, Reshape(z2, n, 16), r)
			// Nonzero biases, so their effect on the ReLU is exercised.
			for _, b := range []*Value{b1, b2} {
				for i := range b.Init.V {
					b.Init.V[i] = r.Float32()*2 - 1
				}
			}
			roots := []*Value{out}

			c := make([]float32, tensor.Size(out.Shape))
			for i := range c {
				c[i] = r.Float32()*2 - 1
			}
			loss := func() float64 {
				if err := ForwardEvaluate(acc, roots); err != nil {
					t.Fatalf("ForwardEvaluate: %v", err)
				}
				var j float64
				for i, v := range get(t, out).V {
					j += float64(c[i]) * float64(v)
				}
				return j
			}

			loss()
			setGrad(t, acc, out, c)
			if err := Backpropagate(acc, roots); err != nil {
				t.Fatalf("Backpropagate: %v", err)
			}

			const eps = 1e-3
			for _, check := range []struct {
				name string
				v    *Value
			}{
				{"x", x}, {"w1", w1}, {"b1", b1}, {"w2", w2}, {"b2", b2}, {"wd", wd}, {"bd", bd},
			} {
				got := grad(t, check.v).V
				vals := get(t, check.v).V
				for i := range vals {
					orig := vals[i]
					vals[i] = orig + eps
					set(t, acc, check.v, vals)
					jp := loss()
					vals[i] = orig - eps
					set(t, acc, check.v, vals)
					jm := loss()
					vals[i] = orig
					set(t, acc, check.v, vals)
					want := (jp - jm) / (2 * eps)
					if math.Abs(float64(got[i])-want) > 2e-3+1e-2*math.Abs(want) {
						t.Errorf("%s.DJDY.V[%d] = %v, finite difference gives %v", check.name, i, got[i], want)
					}
				}
			}
		})
	}
}

func TestReshapeGradientAccumulates(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			// x feeds both a reshape and, directly, an add; its gradient
			// must be the sum of both paths.
			xv := array.MakeAF32(2, 3)
			for i := range xv.V {
				xv.V[i] = float32(i)
			}
			x := Concrete(xv)
			x.RequiresGrad = true
			flat := Reshape(x, 6)
			back := Reshape(flat, 2, 3)
			out := Add(back, x)

			if err := ForwardEvaluate(acc, []*Value{out}); err != nil {
				t.Fatalf("ForwardEvaluate: %v", err)
			}
			for i, v := range get(t, out).V {
				if v != 2*float32(i) {
					t.Fatalf("out.Y.V[%d] = %v, want %v", i, v, 2*float32(i))
				}
			}
			if got := flat.Y.Shape(); len(got) != 1 || got[0] != 6 {
				t.Fatalf("flat.Y.Shape() = %v, want [6]", got)
			}

			g := make([]float32, 6)
			for i := range g {
				g[i] = float32(i + 1)
			}
			setGrad(t, acc, out, g)
			if err := Backpropagate(acc, []*Value{out}); err != nil {
				t.Fatalf("Backpropagate: %v", err)
			}
			for i, v := range grad(t, x).V {
				if want := 2 * float32(i+1); v != want {
					t.Errorf("x.DJDY.V[%d] = %v, want %v", i, v, want)
				}
			}
		})
	}
}
