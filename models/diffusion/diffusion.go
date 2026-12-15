// Package diffusion is what this repo's text-to-image models have in common:
// a Generator makes an image from a prompt. flux.NewGenerator (Flux-dev) and
// zimage.NewGenerator (Z-Image and Z-Image-Turbo) are Generators; auto.Load
// loads any of them, from its files.
package diffusion

import (
	"context"
	"fmt"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// Request asks for an image. Zero fields other than Prompt, Width and Height
// are the model's defaults (see Generator.Defaults).
type Request struct {
	// Prompt describes the image.
	Prompt string
	// T5Prompt is a different prompt for Flux's T5-XXL encoder; Prompt if
	// empty. Models with one text encoder reject it.
	T5Prompt string
	// NegativePrompt describes what the image shouldn't be like. It needs
	// classifier-free guidance (CFG other than 1); with it, an empty
	// NegativePrompt is the empty prompt's encoding, as ComfyUI's
	// CLIPTextEncode gives it.
	NegativePrompt string

	// Width and Height are the image's size, multiples of 16.
	Width, Height int
	// Steps is the number of sampling steps.
	Steps int
	// Shift shifts the noise schedule toward high noise.
	Shift float64
	// CFG is the classifier-free guidance scale, KSampler's cfg: each step,
	// the model runs on the prompt and on the negative prompt, and the
	// result is pushed CFG times as far from the negative's as the
	// prompt's is. At 1 there's no guidance, and the model runs once.
	// Models that can't guide this way reject anything but 1.
	CFG float64
	// Guidance is Flux's distilled guidance scale, which steers the model
	// in one run (FluxGuidance), unlike CFG. Models without it reject it.
	Guidance float64
	// Seed seeds the noise. The same seed gives the same image (but not
	// ComfyUI's image for that seed).
	Seed uint64

	// Progress, if not nil, is called as generation goes on.
	Progress func(Progress)
}

// Check returns an error if r, with the model's defaults filled in, can't be
// generated.
func (r Request) Check() error {
	switch {
	case r.Prompt == "":
		return fmt.Errorf("the prompt is empty")
	case r.Width < 16 || r.Height < 16 || r.Width%16 != 0 || r.Height%16 != 0:
		return fmt.Errorf("the size is %dx%d; want multiples of 16", r.Width, r.Height)
	case r.Steps < 1:
		return fmt.Errorf("%d steps; want at least 1", r.Steps)
	case r.Shift <= 0:
		return fmt.Errorf("the shift is %g; want more than 0", r.Shift)
	case r.CFG <= 0:
		return fmt.Errorf("the CFG scale is %g; want more than 0", r.CFG)
	case r.NegativePrompt != "" && r.CFG == 1:
		return fmt.Errorf("a negative prompt needs classifier-free guidance: a CFG scale other than 1")
	}
	return nil
}

// Report calls r.Progress, if it isn't nil.
func (r Request) Report(p Progress) {
	if r.Progress != nil {
		r.Progress(p)
	}
}

// Stage is a stage of generating an image. Each loads its model, and frees
// it before the next: the models don't all fit in GPU memory together.
type Stage int

const (
	// Encoding runs the text encoders on the prompt.
	Encoding Stage = iota
	// Sampling runs the diffusion model, from noise to a latent.
	Sampling
	// Decoding runs the VAE, from the latent to the image.
	Decoding
)

func (s Stage) String() string {
	switch s {
	case Encoding:
		return "encoding"
	case Sampling:
		return "sampling"
	case Decoding:
		return "decoding"
	}
	return fmt.Sprintf("Stage(%d)", int(s))
}

// Progress is how far generation has gone. It's reported as each stage
// begins (sampling with Step 0, before its model loads) and after each
// sampling step.
type Progress struct {
	Stage Stage
	// Step is, while sampling, how many of the Steps are done.
	Step, Steps int
	// BF16 is, while sampling, whether matrices are multiplied in bf16.
	BF16 bool
}

// Generator is a text-to-image model.
type Generator interface {
	// Defaults returns req with its zero fields that have defaults set to
	// the model's.
	Defaults(req Request) Request
	// Generate makes the image req asks for: (H, W, 3), with values in
	// [0, 1]. It stops between sampling steps if ctx is done.
	Generate(ctx context.Context, req Request) (*array.AF32, error)
	// Close frees the model.
	Close()
}

// EnableBF16 turns on bf16 matrix multiplication on acc, if acc can (see
// wgpuops.Accelerator.SetBF16), and says whether it did. Turn it off again
// with DisableBF16.
func EnableBF16(acc toolbox.Accelerator) bool {
	b, ok := acc.(interface{ SetBF16(bool) bool })
	return ok && b.SetBF16(true)
}

// DisableBF16 turns off what EnableBF16 turned on.
func DisableBF16(acc toolbox.Accelerator) {
	if b, ok := acc.(interface{ SetBF16(bool) bool }); ok {
		b.SetBF16(false)
	}
}
