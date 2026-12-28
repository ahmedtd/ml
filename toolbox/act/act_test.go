package act

import (
	"math"
	"testing"
)

// TestDFMatchesFiniteDifference checks each derivative against a central
// difference of F.
func TestDFMatchesFiniteDifference(t *testing.T) {
	const h = 1e-5
	for _, a := range []Activation{GELUTanh, QuickGELU, SiLU, Tanh, Sigmoid, Softplus, SiTUGate, SiTUValue, SignedSqrt, Sin, GELU} {
		for x := -8.0; x <= 8.0; x += 0.125 {
			if a == SignedSqrt && x == 0 {
				continue // it jumps from -1e-3 to 1e-3 there
			}
			want := (a.F(x+h) - a.F(x-h)) / (2 * h)
			if got := a.DF(x); math.Abs(got-want) > 1e-7 {
				t.Errorf("%v.DF(%v) = %v, finite difference gives %v", a, x, got, want)
			}
		}
	}
}

// TestKnownValues checks F against values from PyTorch:
// torch.nn.functional.gelu(x, approximate="tanh") and gelu(x), x*torch.sigmoid(1.702*x),
// torch.nn.functional.silu(x), torch.tanh(x), torch.sigmoid(x),
// torch.nn.functional.softplus(x), 4*torch.tanh(x/4)*torch.sigmoid(x) and
// 25*torch.tanh(x/25).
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
		{Sigmoid, 1, 0.7310585786300049},
		{Sigmoid, -2, 0.11920292202211755},
		{Softplus, 1, 1.3132616875182228},
		{Softplus, -2, 0.1269280110429725},
		{Softplus, 30, 30},
		{SiTUGate, 1, 0.7161995568672704},
		{SiTUGate, -2, -0.22034286184779028},
		{SiTUValue, 1, 0.9994670077790893},
		{SiTUValue, 30, 20.84136517530388},
		// sign(x) * sqrt(max(|x|, 1e-6)), as Qwen4's PLE gate.
		{SignedSqrt, 4, 2},
		{SignedSqrt, -0.25, -0.5},
		{SignedSqrt, 1e-9, 1e-3},
		{SignedSqrt, 0, 0},
		{Sin, 1, 0.8414709848078965},
		{Sin, -2, -0.9092974268256817},
		{GELU, 1, 0.8413447460685429},
		{GELU, -2, -0.04550026389635842},
	} {
		if got := c.a.F(c.x); math.Abs(got-c.want) > 1e-9 {
			t.Errorf("%v.F(%v) = %.15g, want %.15g", c.a, c.x, got, c.want)
		}
	}
}

func TestCheck(t *testing.T) {
	for _, a := range []Activation{GELUTanh, QuickGELU, SiLU, Tanh, Sigmoid, Softplus, SiTUGate, SiTUValue, SignedSqrt, Sin, GELU} {
		if err := a.Check(); err != nil {
			t.Errorf("%v.Check() = %v", a, err)
		}
	}
	for _, a := range []Activation{0, GELU + 1, -1} {
		if err := a.Check(); err == nil {
			t.Errorf("%v.Check() succeeded", a)
		}
	}
}
