package act

import (
	"math"
	"testing"
)

// TestDFMatchesFiniteDifference checks each derivative against a central
// difference of F.
func TestDFMatchesFiniteDifference(t *testing.T) {
	const h = 1e-5
	for _, a := range []Activation{GELUTanh, QuickGELU, SiLU, Tanh} {
		for x := -8.0; x <= 8.0; x += 0.125 {
			want := (a.F(x+h) - a.F(x-h)) / (2 * h)
			if got := a.DF(x); math.Abs(got-want) > 1e-7 {
				t.Errorf("%v.DF(%v) = %v, finite difference gives %v", a, x, got, want)
			}
		}
	}
}

// TestKnownValues checks F against values from PyTorch:
// torch.nn.functional.gelu(x, approximate="tanh"), x*torch.sigmoid(1.702*x),
// torch.nn.functional.silu(x), and torch.tanh(x).
func TestKnownValues(t *testing.T) {
	for _, c := range []struct {
		a    Activation
		x    float64
		want float64
	}{
		{GELUTanh, 1, 0.8411919906082768},
		{GELUTanh, -2, -0.04540230591222494},
		{QuickGELU, 1, 0.8457957659328212},
		{QuickGELU, -2, -0.06434137685579186},
		{SiLU, 1, 0.7310585786300049},
		{SiLU, -2, -0.2384058440442351},
		{Tanh, 1, 0.7615941559557649},
		{Tanh, -2, -0.9640275800758169},
	} {
		if got := c.a.F(c.x); math.Abs(got-c.want) > 1e-9 {
			t.Errorf("%v.F(%v) = %.15g, want %.15g", c.a, c.x, got, c.want)
		}
	}
}

func TestCheck(t *testing.T) {
	for _, a := range []Activation{GELUTanh, QuickGELU, SiLU, Tanh} {
		if err := a.Check(); err != nil {
			t.Errorf("%v.Check() = %v", a, err)
		}
	}
	for _, a := range []Activation{0, Tanh + 1, -1} {
		if err := a.Check(); err == nil {
			t.Errorf("%v.Check() succeeded", a)
		}
	}
}
