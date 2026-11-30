package autograd

import (
	"math"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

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
