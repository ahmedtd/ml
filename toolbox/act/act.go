// Package act defines the elementwise activation functions supported by the
// Accelerator implementations, with float64 host definitions that serve as
// their specification and as test references.
package act

import (
	"fmt"
	"math"
)

// Activation selects an elementwise activation function.  The zero value is
// invalid.
type Activation int

const (
	// GELUTanh is the tanh approximation of GELU, used by T5 v1.1 ("gelu_new",
	// "gelu_pytorch_tanh"), Gemma, and Flux:
	//
	//	0.5 x (1 + tanh(sqrt(2/π) (x + 0.044715 x³)))
	GELUTanh Activation = iota + 1

	// QuickGELU is CLIP's sigmoid approximation of GELU: x σ(1.702 x).
	QuickGELU

	// SiLU (also called swish) is x σ(x).
	SiLU

	// Tanh is the hyperbolic tangent.
	Tanh

	// Sigmoid is the logistic function σ(x) = 1 / (1 + exp(-x)).
	Sigmoid

	// Softplus is log(1 + exp(x)), a smooth max(x, 0).
	Softplus

	// SiTUGate and SiTUValue are the parts of MOSS-Image's SiTU, a gated
	// activation like SwiGLU with both parts soft-capped:
	//
	//	SiTU(h, g) = SiTUGate(g) * SiTUValue(h)
	//	SiTUGate(x) = 4 tanh(x/4) σ(x)
	//	SiTUValue(x) = 25 tanh(x/25)
	SiTUGate
	SiTUValue

	// SignedSqrt is a square root that keeps the sign, with its argument's
	// magnitude floored at 1e-6, as Qwen4's PLE gate has it:
	//
	//	sign(x) sqrt(max(|x|, 1e-6))
	//
	// It's 0 at 0.
	SignedSqrt

	// Sin is the sine, of an angle in radians.  On a GPU, it's only as
	// accurate as the driver's, which for arguments well outside [-π, π]
	// can be poor: reduce large phases first.
	Sin

	// GELU is the exact GELU, x Φ(x), where Φ is the standard normal
	// distribution's cumulative function: PyTorch's default, and BART's
	// "gelu".
	GELU
)

// geluC is sqrt(2/π).
const geluC = 0.7978845608028654

func (a Activation) String() string {
	switch a {
	case GELUTanh:
		return "GELUTanh"
	case QuickGELU:
		return "QuickGELU"
	case SiLU:
		return "SiLU"
	case Tanh:
		return "Tanh"
	case Sigmoid:
		return "Sigmoid"
	case Softplus:
		return "Softplus"
	case SiTUGate:
		return "SiTUGate"
	case SiTUValue:
		return "SiTUValue"
	case SignedSqrt:
		return "SignedSqrt"
	case Sin:
		return "Sin"
	case GELU:
		return "GELU"
	}
	return fmt.Sprintf("Activation(%d)", int(a))
}

// Check returns an error if a is not one of the defined activations.
func (a Activation) Check() error {
	switch a {
	case GELUTanh, QuickGELU, SiLU, Tanh, Sigmoid, Softplus, SiTUGate, SiTUValue, SignedSqrt, Sin, GELU:
		return nil
	}
	return fmt.Errorf("invalid activation %v", a)
}

func sigmoid(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

// F evaluates the activation at x.  It panics if a is invalid.
func (a Activation) F(x float64) float64 {
	switch a {
	case GELUTanh:
		return 0.5 * x * (1 + math.Tanh(geluC*(x+0.044715*x*x*x)))
	case QuickGELU:
		return x * sigmoid(1.702*x)
	case SiLU:
		return x * sigmoid(x)
	case Tanh:
		return math.Tanh(x)
	case Sigmoid:
		return sigmoid(x)
	case Softplus:
		return max(x, 0) + math.Log1p(math.Exp(-math.Abs(x)))
	case SiTUGate:
		return 4 * math.Tanh(x/4) * sigmoid(x)
	case SiTUValue:
		return 25 * math.Tanh(x/25)
	case SignedSqrt:
		if x == 0 {
			return 0
		}
		return math.Copysign(math.Sqrt(max(math.Abs(x), 1e-6)), x)
	case Sin:
		return math.Sin(x)
	case GELU:
		return 0.5 * x * math.Erfc(-x/math.Sqrt2)
	}
	panic(fmt.Sprintf("invalid activation %v", a))
}

// DF evaluates the derivative of the activation at x.  It panics if a is
// invalid.
func (a Activation) DF(x float64) float64 {
	switch a {
	case GELUTanh:
		t := math.Tanh(geluC * (x + 0.044715*x*x*x))
		return 0.5*(1+t) + 0.5*x*(1-t*t)*geluC*(1+3*0.044715*x*x)
	case QuickGELU:
		s := sigmoid(1.702 * x)
		return s + 1.702*x*s*(1-s)
	case SiLU:
		s := sigmoid(x)
		return s * (1 + x*(1-s))
	case Tanh:
		t := math.Tanh(x)
		return 1 - t*t
	case Sigmoid:
		s := sigmoid(x)
		return s * (1 - s)
	case Softplus:
		return sigmoid(x)
	case SiTUGate:
		t, s := math.Tanh(x/4), sigmoid(x)
		return (1-t*t)*s + 4*t*s*(1-s)
	case SiTUValue:
		t := math.Tanh(x / 25)
		return 1 - t*t
	case SignedSqrt:
		if math.Abs(x) <= 1e-6 {
			return 0
		}
		return 0.5 / math.Sqrt(math.Abs(x))
	case Sin:
		return math.Cos(x)
	case GELU:
		return 0.5*math.Erfc(-x/math.Sqrt2) + x*math.Exp(-0.5*x*x)/math.Sqrt(2*math.Pi)
	}
	panic(fmt.Sprintf("invalid activation %v", a))
}
