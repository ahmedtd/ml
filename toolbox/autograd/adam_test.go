package autograd

import (
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

// TestAdamMatchesToolbox trains the same network, from the same initial
// weights, with toolbox's reference Adam implementation and with autograd's,
// and checks that they end up with the same weights.  The toolbox side always
// uses the SIMD accelerator; the autograd side uses each accelerator in turn.
func TestAdamMatchesToolbox(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			const (
				batchSize = 16
				steps     = 10
				alpha     = 0.01
			)
			sizes := []int{6, 8, 5, 3}

			r := rand.New(rand.NewSource(1))

			// Classification data: the label is the index of the largest of the
			// first 3 inputs.
			x := array.MakeAF32(batchSize, sizes[0])
			for i := range x.V {
				x.V[i] = r.Float32()*2 - 1
			}
			y := array.MakeAF32(batchSize)
			for k := range batchSize {
				best := 0
				for i := 1; i < 3; i++ {
					if x.At2(k, i) > x.At2(k, best) {
						best = i
					}
				}
				y.V[k] = float32(best)
			}

			// Reference network: ReLU hidden layers, linear output.
			net := &toolbox.Network{LossFunction: toolbox.SparseCategoricalCrossEntropyFromLogits}
			for l := 0; l+1 < len(sizes); l++ {
				act := toolbox.ReLU
				if l+2 == len(sizes) {
					act = toolbox.Linear
				}
				net.Layers = append(net.Layers, toolbox.MakeDense(act, sizes[l], sizes[l+1], r))
			}

			// The same network as an autograd graph, with the weights copied over.
			x0 := Concrete(array.MakeAF32(batchSize, sizes[0]))
			var ws, bs []*Value
			out := x0
			for l, lay := range net.Layers {
				var w, b *Value
				out, w, b = DenseLayer(sizes[l], sizes[l+1], out, r)
				copy(w.Y.V, lay.W.V)
				copy(b.Y.V, lay.B.V)
				ws = append(ws, w)
				bs = append(bs, b)
				if lay.Activation == toolbox.ReLU {
					out = ReLUValue(out)
				}
			}
			roots := []*Value{out}
			initialW0 := append([]float32(nil), ws[0].Y.V...)

			aep := net.MakeAdamParameters(simdops.Accelerator{}, alpha, batchSize)
			adam := NewAdam(alpha)
			for range steps {
				if err := net.AdamStep(x, y, aep); err != nil {
					t.Fatalf("toolbox AdamStep: %v", err)
				}

				x0.Y = x
				if err := ForwardEvaluate(acc, roots); err != nil {
					t.Fatalf("ForwardEvaluate: %v", err)
				}
				toolbox.SparseCategoricalCrossEntropyLossGradient(y, out.Y, out.DJDY)
				if err := Backpropagate(acc, roots); err != nil {
					t.Fatalf("Backpropagate: %v", err)
				}
				adam.Step(roots)
			}

			if adam.Steps() != steps {
				t.Errorf("adam.Steps() = %d, want %d", adam.Steps(), steps)
			}

			for l, lay := range net.Layers {
				for _, p := range []struct {
					name      string
					want, got *array.AF32
				}{
					{"W", lay.W, ws[l].Y},
					{"B", lay.B, bs[l].Y},
				} {
					for i := range p.want.V {
						// The two implementations sum gradients in different orders,
						// and Adam normalizes each update by the gradient magnitude,
						// so allow a small difference relative to the step size.
						if math.Abs(float64(p.got.V[i]-p.want.V[i])) > 1e-4 {
							t.Fatalf("layer %d %s.V[%d] = %v, toolbox has %v", l, p.name, i, p.got.V[i], p.want.V[i])
						}
					}
				}
			}

			// Make sure training did something, so the comparison above means
			// something.  Each step moves a weight by up to ~alpha.
			var maxMove float64
			for i, v := range ws[0].Y.V {
				maxMove = max(maxMove, math.Abs(float64(v-initialW0[i])))
			}
			if maxMove < alpha {
				t.Errorf("first layer weights moved by at most %v; expected training to move them more", maxMove)
			}

		})
	}
}

// TestAdamOnlyUpdatesTrainable checks that Step leaves non-trainable values
// (such as the graph's input) alone.
func TestAdamOnlyUpdatesTrainable(t *testing.T) {
	xv := array.MakeAF32(2, 2)
	copy(xv.V, []float32{1, -2, 3, -4})
	pv := array.MakeAF32(2, 2)
	copy(pv.V, []float32{0.5, 0.5, 0.5, 0.5})

	x := Concrete(xv)
	p := Parameter(pv)
	out := Add(x, p)
	roots := []*Value{out}

	acc := simdops.Accelerator{}
	if err := ForwardEvaluate(acc, roots); err != nil {
		t.Fatalf("ForwardEvaluate: %v", err)
	}
	for i := range out.DJDY.V {
		out.DJDY.V[i] = 1
	}
	if err := Backpropagate(acc, roots); err != nil {
		t.Fatalf("Backpropagate: %v", err)
	}
	NewAdam(0.1).Step(roots)

	for i, want := range []float32{1, -2, 3, -4} {
		if x.Y.V[i] != want {
			t.Errorf("non-trainable x.Y.V[%d] = %v, want %v", i, x.Y.V[i], want)
		}
	}
	if x.AdamM != nil {
		t.Errorf("non-trainable x got Adam state")
	}
	// On the first step, Adam moves each parameter by almost exactly alpha
	// against the sign of its gradient.
	for i, v := range p.Y.V {
		if math.Abs(float64(v-0.4)) > 1e-5 {
			t.Errorf("p.Y.V[%d] = %v, want 0.4", i, v)
		}
	}
}
