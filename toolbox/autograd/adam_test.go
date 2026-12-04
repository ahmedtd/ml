package autograd

import (
	"math"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
)

// TestAdamOnlyUpdatesTrainable checks that Step leaves non-trainable values
// (such as the graph's input) alone.
func TestAdamOnlyUpdatesTrainable(t *testing.T) {
	xv := array.MakeAF32(2, 2)
	copy(xv.V, []float32{1, -2, 3, -4})
	pv := array.MakeAF32(2, 2)
	copy(pv.V, []float32{0.5, 0.5, 0.5, 0.5})

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			x := Concrete(xv)
			p := Parameter(pv)
			out := Add(x, p)
			roots := []*Value{out}

			if err := ForwardEvaluate(acc, roots); err != nil {
				t.Fatalf("ForwardEvaluate: %v", err)
			}
			setGrad(t, acc, out, constant(4, 1))
			if err := Backpropagate(acc, roots); err != nil {
				t.Fatalf("Backpropagate: %v", err)
			}
			if err := NewAdam(0.1).Step(acc, roots); err != nil {
				t.Fatalf("Step: %v", err)
			}

			for i, want := range []float32{1, -2, 3, -4} {
				if got := get(t, x).V[i]; got != want {
					t.Errorf("non-trainable x.Y.V[%d] = %v, want %v", i, got, want)
				}
			}
			if x.AdamM != nil {
				t.Errorf("non-trainable x got Adam state")
			}
			// On the first step, Adam moves each parameter by almost exactly
			// alpha against the sign of its gradient.
			for i, v := range get(t, p).V {
				if math.Abs(float64(v-0.4)) > 1e-5 {
					t.Errorf("p.Y.V[%d] = %v, want 0.4", i, v)
				}
			}
		})
	}
}
