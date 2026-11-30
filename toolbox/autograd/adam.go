package autograd

import (
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/chewxy/math32"
)

// Adam updates the trainable parameters of a value graph using the Adam
// optimizer (Kingma & Ba, https://arxiv.org/abs/1412.6980).
//
// Adam holds the optimizer state that is shared across the whole graph.  The
// per-parameter state (the moment estimates) lives on each trainable Value, in
// AdamM and AdamV.
type Adam struct {
	// Hyperparameters.  NewAdam fills in the usual defaults; they may be
	// changed before the first call to Step.
	Alpha, Beta1, Beta2, Epsilon float32

	// beta1T and beta2T are Beta1^t and Beta2^t, where t is the 1-based
	// number of the upcoming step.  They correct the moment estimates for
	// their bias toward the zero initialization.
	beta1T, beta2T float32

	// step is the number of completed steps.
	step int
}

// NewAdam returns an Adam optimizer with step size alpha and the default
// values for the other hyperparameters.
func NewAdam(alpha float32) *Adam {
	return &Adam{
		Alpha:   alpha,
		Beta1:   0.9,
		Beta2:   0.999,
		Epsilon: 1e-7,
	}
}

// Steps returns the number of steps taken so far.
func (o *Adam) Steps() int {
	return o.step
}

// Step updates every trainable Value reachable from roots, using the gradients
// that Backpropagate left in each one's DJDY.
func (o *Adam) Step(roots []*Value) {
	if o.step == 0 {
		o.beta1T = o.Beta1
		o.beta2T = o.Beta2
	}

	beta1, beta2, epsilon := o.Beta1, o.Beta2, o.Epsilon

	// Fold the bias corrections for both moments into the step size.
	alphaT := o.Alpha * math32.Sqrt(1-o.beta2T) / (1 - o.beta1T)

	for _, p := range TopologicalSort(roots) {
		if !p.Trainable {
			continue
		}
		if p.AdamM == nil {
			p.AdamM = array.AF32CopyShape(p.Y)
			p.AdamV = array.AF32CopyShape(p.Y)
		}

		y := p.Y.V
		g := p.DJDY.V[:len(y)]
		m := p.AdamM.V[:len(y)]
		v := p.AdamV.V[:len(y)]
		for i := range y {
			m[i] = beta1*m[i] + (1-beta1)*g[i]
			v[i] = beta2*v[i] + (1-beta2)*g[i]*g[i]
			y[i] -= alphaT * m[i] / (math32.Sqrt(v[i]) + epsilon)
		}
	}

	o.beta1T *= beta1
	o.beta2T *= beta2
	o.step++
}
