package autograd

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox"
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

// Step updates every trainable Value reachable from roots on acc, using the
// gradients that Backpropagate left in each one's DJDY.
func (o *Adam) Step(acc toolbox.Accelerator, roots []*Value) error {
	if o.step == 0 {
		o.beta1T = o.Beta1
		o.beta2T = o.Beta2
	}

	// Fold the bias corrections for both moments into the step size.
	alphaT := o.Alpha * math32.Sqrt(1-o.beta2T) / (1 - o.beta1T)

	for _, p := range TopologicalSort(roots) {
		if !p.Trainable {
			continue
		}
		if p.acc != acc {
			return fmt.Errorf("parameter %d is not allocated on this accelerator", p.ID)
		}
		if p.AdamM == nil {
			m, err := acc.Alloc(p.Shape...)
			if err != nil {
				return fmt.Errorf("while allocating Adam state: %w", err)
			}
			v, err := acc.Alloc(p.Shape...)
			if err != nil {
				acc.Free(m)
				return fmt.Errorf("while allocating Adam state: %w", err)
			}
			p.AdamM, p.AdamV = m, v
		}
		if err := acc.AdamUpdate(p.Y, p.DJDY, p.AdamM, p.AdamV, alphaT, o.Beta1, o.Beta2, o.Epsilon); err != nil {
			return fmt.Errorf("while updating parameter %d: %w", p.ID, err)
		}
	}

	o.beta1T *= o.Beta1
	o.beta2T *= o.Beta2
	o.step++
	return nil
}
