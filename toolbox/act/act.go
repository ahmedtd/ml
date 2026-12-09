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
	}
	return fmt.Sprintf("Activation(%d)", int(a))
}

// Check returns an error if a is not one of the defined activations.
func (a Activation) Check() error {
	switch a {
	case GELUTanh, QuickGELU, SiLU, Tanh:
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
	}
	panic(fmt.Sprintf("invalid activation %v", a))
}
