package mossimage

import (
	"fmt"
	"math"
	"slices"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox/array"
)

// The sampling defaults of the release's pipeline and user guide.
const (
	// DefaultSteps is the number of sampling steps; the guide recommends
	// at least 50.
	DefaultSteps = 50
	// DefaultCFG is the classifier-free guidance scale; the guide
	// recommends 3 to 6, more for short prompts.
	DefaultCFG = 3
	// DefaultShift shifts the noise schedule toward high noise.
	DefaultShift = 5
)

// DefaultUncondSkip are the blocks that the negative prompt's pass leaves
// out, by default: the pipeline's uncond_skip_layers.
var DefaultUncondSkip = []int{22}

// trainingSteps is the number of noise levels the model was trained on.
const trainingSteps = 1000

// Sigmas returns the noise levels of a schedule of up to steps steps, from 1
// down to 0: MOSSImageScheduler's. The shifted levels are snapped to the
// nearest of the trainingSteps the model was trained on, and repeats are
// dropped, so there may be fewer than steps. The arithmetic is float32, as
// PyTorch's, so the values are identical.
func Sigmas(shift float32, steps int) []float32 {
	grid := func(count int, shift float32) []float32 {
		lower := float64(shift) / (trainingSteps + float64(shift) - 1)
		v := linspace(1, float32(lower), count)
		for i, x := range v {
			v[i] = shift * x / (1 + (shift-1)*x)
		}
		return v
	}
	training := grid(trainingSteps, 1)
	slices.Reverse(training)
	var sigmas []float32
	for _, s := range grid(steps, shift) {
		// searchsorted, then the nearer neighbour, the lower if tied.
		upper, _ := slices.BinarySearch(training, s)
		upper = min(upper, trainingSteps-1)
		lower := max(upper-1, 0)
		nearest := upper
		if abs32(s-training[lower]) <= abs32(training[upper]-s) {
			nearest = lower
		}
		if t := training[nearest]; len(sigmas) == 0 || sigmas[len(sigmas)-1] != t {
			sigmas = append(sigmas, t)
		}
	}
	return append(sigmas, 0)
}

func abs32(x float32) float32 { return float32(math.Abs(float64(x))) }

// linspace is torch.linspace in float32 on the CPU: the first half counts up
// from start, the second down from end, each value start + step*i rounded
// once, as a fused multiply-add does. (Here, with a float32 step and i < 2^24,
// that's exact in float64, which then rounds once to float32.)
func linspace(start, end float32, n int) []float32 {
	v := make([]float32, n)
	if n == 1 {
		v[0] = start
		return v
	}
	step := float64((end - start) / float32(n-1))
	for i := range v {
		if i < n/2 {
			v[i] = float32(math.FMA(step, float64(i), float64(start)))
		} else {
			v[i] = float32(math.FMA(-step, float64(n-1-i), float64(end)))
		}
	}
	return v
}

// Velocity returns the DiT as a flow model conditioned on txt, the text
// encoder's output, leaving out the given blocks.
func (d *DiT) Velocity(txt *array.AF32, skip ...int) flux.Velocity {
	return func(x *array.AF32, sigma float32) (*array.AF32, error) {
		// The pipeline's timesteps are its sigmas times 1000, in float32.
		return d.Forward(x, txt, sigma*trainingSteps, skip...)
	}
}

// Guided returns classifier-free guidance of cond away from uncond with the
// given scale: uncond + scale*(cond - uncond), as the pipeline computes it.
// It runs cond and then uncond, each once a step.
func Guided(cond, uncond flux.Velocity, scale float32) flux.Velocity {
	return func(x *array.AF32, sigma float32) (*array.AF32, error) {
		c, err := cond(x, sigma)
		if err != nil {
			return nil, err
		}
		u, err := uncond(x, sigma)
		if err != nil {
			return nil, fmt.Errorf("the negative prompt: %w", err)
		}
		out := array.MakeAF32(c.Shape...)
		for i, ci := range c.V {
			out.V[i] = u.V[i] + scale*(ci-u.V[i])
		}
		return out, nil
	}
}

// Sample integrates from noise to a latent with Euler steps, as the
// pipeline's scheduler does. noise has the latent's shape (C, H, W), and
// sigmas is from Sigmas. step, if non-nil, is called before each step.
func Sample(model flux.Velocity, noise *array.AF32, sigmas []float32, step func(i int)) (*array.AF32, error) {
	if len(sigmas) < 2 {
		return nil, fmt.Errorf("sigmas are %v, want at least 2", sigmas)
	}
	x := noise
	for i := range len(sigmas) - 1 {
		if step != nil {
			step(i)
		}
		v, err := model(x, sigmas[i])
		if err != nil {
			return nil, fmt.Errorf("step %d: %w", i, err)
		}
		if len(v.V) != len(x.V) {
			return nil, fmt.Errorf("step %d: the model returned %v for a latent %v", i, v.Shape, x.Shape)
		}
		dt := sigmas[i+1] - sigmas[i]
		out := array.MakeAF32(x.Shape...)
		for j, xj := range x.V {
			out.V[j] = xj + dt*v.V[j]
		}
		x = out
	}
	return x, nil
}
