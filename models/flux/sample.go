package flux

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/array"
)

// The defaults of ComfyUI's ModelSamplingFlux node, which interpolates the
// schedule's shift from BaseShift at 256 image tokens to MaxShift at 4096
// (a 1024x1024 image).
const (
	DefaultMaxShift  = 1.15
	DefaultBaseShift = 0.5
)

// sigmaTableSize is the number of entries in ComfyUI's sigma table.
const sigmaTableSize = 10000

// Shift returns the schedule shift for a width x height image, as ComfyUI's
// ModelSamplingFlux node computes it. Without the node, ComfyUI uses
// DefaultMaxShift, the value at 1024x1024.
func Shift(width, height int, maxShift, baseShift float64) float64 {
	const x1, x2 = 256, 4096
	m := (maxShift - baseShift) / (x2 - x1)
	b := baseShift - m*x1
	return (float64(width*height)/(8*8*2*2))*m + b
}

// Sigmas returns the noise levels for steps steps of sampling, from 1 down
// to 0, so steps+1 of them: ComfyUI's "simple" scheduler over the sigma table
// of comfy/model_sampling.py ModelSamplingFlux, whose entry for t in (0, 1]
// is e^shift / (e^shift + 1/t - 1). The arithmetic is float32 and in the
// same order as PyTorch's, so the values are identical.
func Sigmas(shift float64, steps int) []float32 {
	if steps < 1 {
		return []float32{0}
	}
	e := float32(math.Exp(shift))
	table := func(i int) float32 { // entry i of sigmas, for t = (i+1) / 10000
		t := float32(i+1) / sigmaTableSize
		// PyTorch computes scalar / tensor as reciprocal and multiply.
		return e * (1 / (e + (1/t - 1)))
	}
	stride := float64(sigmaTableSize) / float64(steps)
	sigmas := make([]float32, 0, steps+1)
	for x := range steps {
		sigmas = append(sigmas, table(sigmaTableSize-1-int(float64(x)*stride)))
	}
	return append(sigmas, 0)
}

// Velocity is a flow model: the velocity v at the noisy latent x (C, H, W)
// and noise level sigma, such that x - sigma*v estimates the clean latent.
type Velocity func(x *array.AF32, sigma float32) (*array.AF32, error)

// SampleEuler integrates from noise to a latent with Euler steps, as
// ComfyUI's KSampler with the "euler" sampler does for text-to-image (an
// empty starting latent, cfg 1). noise has the latent's shape (C, H, W), and
// sigmas comes from Sigmas. step, if non-nil, is called with each step's
// input x. The result is a latent for VAE.Decode.
func SampleEuler(model Velocity, noise *array.AF32, sigmas []float32, cfg VAEConfig, step func(i int, x *array.AF32)) (*array.AF32, error) {
	if len(sigmas) < 2 {
		return nil, fmt.Errorf("need at least 2 sigmas, got %d", len(sigmas))
	}
	// CONST.noise_scaling: sigma*noise + (1 - sigma)*latent, where the
	// latent is an empty (zero) image in the model's latent format.
	empty := (0 - cfg.Shift) * cfg.Scale
	s0 := sigmas[0]
	x := array.MakeAF32(noise.Shape...)
	for i, n := range noise.V {
		x.V[i] = s0*n + (1-s0)*empty
	}
	for i := range len(sigmas) - 1 {
		if step != nil {
			step(i, x)
		}
		sigma := sigmas[i]
		v, err := model(x, sigma)
		if err != nil {
			return nil, fmt.Errorf("step %d: %w", i, err)
		}
		if len(v.V) != len(x.V) {
			return nil, fmt.Errorf("step %d: the model returned %v for a latent %v", i, v.Shape, x.Shape)
		}
		// As k_diffusion's sample_euler, with CONST.calculate_denoised:
		// denoised = x - v*sigma, d = (x - denoised)/sigma, x += d*dt.
		dt := sigmas[i+1] - sigma
		next := array.MakeAF32(x.Shape...)
		for j, xj := range x.V {
			denoised := xj - v.V[j]*sigma
			d := (xj - denoised) / sigma
			next.V[j] = xj + d*dt
		}
		x = next
	}
	return x, nil
}

// Velocity returns the DiT as a Velocity for latents of the given shape
// (C, H, W), conditioned on the T5 tokens txt (T, 4096) and the CLIP vector
// y (768), with the given distilled guidance (FluxGuidance; 3.5 by
// default).
func (d *DiT) Velocity(txt, y *array.AF32, guidance float32) Velocity {
	p := d.Config.PatchSize
	return func(x *array.AF32, sigma float32) (*array.AF32, error) {
		if len(x.Shape) != 3 || x.Shape[1]%p != 0 || x.Shape[2]%p != 0 {
			return nil, fmt.Errorf("latent has shape %v, want (C, H, W) with H and W multiples of %d", x.Shape, p)
		}
		h, w := x.Shape[1]/p, x.Shape[2]/p
		img, err := Pack(x, p)
		if err != nil {
			return nil, err
		}
		out, err := d.Forward(img, h, w, txt, y, sigma, guidance)
		if err != nil {
			return nil, err
		}
		return Unpack(out, h, w, p)
	}
}
