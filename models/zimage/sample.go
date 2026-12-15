package zimage

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox/array"
)

// DefaultShift is the schedule's shift, which spends more of the steps at
// high noise levels: ComfyUI's for both Z-Image and Z-Image-Turbo.
const DefaultShift = 3

// Release is a release of Z-Image: its transformer, and how ComfyUI's workflow
// for it samples.
type Release struct {
	Name string
	DiT  DiTConfig
	// Steps is the number of sampling steps.
	Steps int
	// CFG is the classifier-free guidance scale. At 1, there's none: the
	// model runs once a step, without a negative prompt.
	CFG float64
}

var (
	// TurboRelease is Z-Image-Turbo, which is distilled to sample in a few
	// steps without guidance.
	TurboRelease = Release{Name: "Z-Image-Turbo", DiT: Turbo, Steps: 8, CFG: 1}
	// BaseRelease is Z-Image, the undistilled model that Z-Image-Turbo was
	// distilled from. It has the same architecture.
	BaseRelease = Release{Name: "Z-Image", DiT: Turbo, Steps: 25, CFG: 4}
)

// Sigmas returns the noise levels for steps steps of sampling, from 1 down to
// 0, so steps+1 of them: ComfyUI's "simple" scheduler over the 1000-entry sigma
// table of comfy/model_sampling.py ModelSamplingDiscreteFlow. The arithmetic is
// float32 and in the same order as PyTorch's, so the values are identical.
func Sigmas(shift float32, steps int) []float32 {
	const tableSize = 1000
	var sigmas []float32
	for x := range steps {
		i := tableSize - 1 - int(float64(x)*(float64(tableSize)/float64(steps)))
		t := float32(i+1) / tableSize
		num, den := shift*t, (shift-1)*t
		sigmas = append(sigmas, num/(1+den))
	}
	return append(sigmas, 0)
}

// Velocity returns the DiT as a flow model conditioned on txt, the text
// encoder's output.
func (d *DiT) Velocity(txt *array.AF32) flux.Velocity {
	return func(x *array.AF32, sigma float32) (*array.AF32, error) { return d.Forward(x, txt, sigma) }
}

// Sample integrates from noise to a latent, as ComfyUI's "res_multistep"
// sampler does for text-to-image: a second-order method that reuses the
// previous step's prediction, so it calls the model once per step. noise has
// the latent's shape (C, H, W), and sigmas is from Sigmas. step, if non-nil, is
// called before each step. The result is a latent for flux.VAE.Decode.
func Sample(model flux.Velocity, noise *array.AF32, sigmas []float32, step func(i int)) (*array.AF32, error) {
	if len(sigmas) < 2 || sigmas[0] != 1 {
		return nil, fmt.Errorf("sigmas are %v, want at least 2, starting at 1", sigmas)
	}
	x := noise
	var old *array.AF32 // the previous step's denoised
	for i := range len(sigmas) - 1 {
		if step != nil {
			step(i)
		}
		sigma, next := sigmas[i], sigmas[i+1]
		v, err := model(x, sigma)
		if err != nil {
			return nil, fmt.Errorf("step %d: %w", i, err)
		}
		if len(v.V) != len(x.V) {
			return nil, fmt.Errorf("step %d: the model returned %v for a latent %v", i, v.Shape, x.Shape)
		}
		denoised, out := array.MakeAF32(x.Shape...), array.MakeAF32(x.Shape...)
		for j, xj := range x.V {
			denoised.V[j] = xj - v.V[j]*sigma
		}
		if old == nil || next == 0 {
			// Euler's method.
			for j, xj := range x.V {
				out.V[j] = xj + (xj-denoised.V[j])/sigma*(next-sigma)
			}
		} else {
			// In terms of t = -log(sigma), the exact solution if denoised
			// changes linearly from the previous step through this one.
			t := func(sigma float32) float64 { return -math.Log(float64(sigma)) }
			h := t(next) - t(sigma)
			c2 := (t(sigmas[i-1]) - t(sigma)) / h
			phi1 := math.Expm1(-h) / -h
			phi2 := (phi1 - 1) / -h
			a := float32(math.Exp(-h))
			b1, b2 := float32(h*(phi1-phi2/c2)), float32(h*phi2/c2)
			for j, xj := range x.V {
				out.V[j] = a*xj + b1*denoised.V[j] + b2*old.V[j]
			}
		}
		x, old = out, denoised
	}
	return x, nil
}
