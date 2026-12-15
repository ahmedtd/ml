package mossimage

import (
	"context"
	"fmt"
	"math/rand/v2"

	"github.com/ahmedtd/ml/models/diffusion"
	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// GeneratorConfig is where a Generator's models are, and how it runs them.
type GeneratorConfig struct {
	// DiT is the release's transformer directory (see LoadDiT).
	DiT string
	// TextEncoder is Qwen3.5-9B, the release's text_encoder directory, and
	// Tokenizer its tokenizer.json (see LoadTextEncoder).
	TextEncoder, Tokenizer string
	// VAE is FLUX.2's VAE, the release's vae directory (see LoadVAE).
	VAE string
	// UncondSkip are the blocks that the negative prompt's pass leaves
	// out, by index from 0: DefaultUncondSkip if nil, none if empty.
	UncondSkip []int
	// FP32 samples in fp32 even if the accelerator can multiply matrices in
	// bf16, which is many times faster.
	FP32 bool
}

// Generator is a diffusion.Generator that runs MOSS-Image as the release's
// pipeline does by default: the prompt and the negative prompt encoded by
// Qwen3.5-9B; classifier-free guidance against the negative prompt, whose
// pass leaves out block 22; Euler sampling on the model's schedule; and
// FLUX.2's VAE. It loads each model when its stage begins and frees it when
// it ends.
type Generator struct {
	acc toolbox.Accelerator
	cfg GeneratorConfig
}

var _ diffusion.Generator = (*Generator)(nil)

// NewGenerator returns a Generator of the models that cfg names, on acc.
func NewGenerator(acc toolbox.Accelerator, cfg GeneratorConfig) *Generator {
	return &Generator{acc: acc, cfg: cfg}
}

// Defaults implements diffusion.Generator: DefaultSteps, DefaultCFG and
// DefaultShift.
func (g *Generator) Defaults(req diffusion.Request) diffusion.Request {
	if req.Steps == 0 {
		req.Steps = DefaultSteps
	}
	if req.CFG == 0 {
		req.CFG = DefaultCFG
	}
	if req.Shift == 0 {
		req.Shift = DefaultShift
	}
	return req
}

// Generate implements diffusion.Generator. MOSS-Image has one text encoder and
// no distilled guidance, so req.T5Prompt and req.Guidance must be zero. The
// schedule may have fewer steps than req.Steps (see Sigmas), which Progress
// reports.
func (g *Generator) Generate(ctx context.Context, req diffusion.Request) (*array.AF32, error) {
	req = g.Defaults(req)
	if err := req.Check(); err != nil {
		return nil, err
	}
	if req.T5Prompt != "" {
		return nil, fmt.Errorf("MOSS-Image has no T5 encoder for a T5 prompt")
	}
	if req.Guidance != 0 {
		return nil, fmt.Errorf("MOSS-Image has no distilled guidance; its classifier-free guidance is CFG")
	}

	req.Report(diffusion.Progress{Stage: diffusion.Encoding})
	txt, neg, err := g.encode(req)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	latent, err := g.sample(ctx, req, txt, neg)
	if err != nil {
		return nil, err
	}

	req.Report(diffusion.Progress{Stage: diffusion.Decoding})
	vae, err := LoadVAE(g.acc, g.cfg.VAE, flux.Flux2VAE)
	if err != nil {
		return nil, err
	}
	defer vae.Close()
	return vae.Decode(latent)
}

// encode encodes the prompt and, if there's guidance, the negative prompt;
// neg is nil if there isn't.
func (g *Generator) encode(req diffusion.Request) (txt, neg *array.AF32, err error) {
	enc, err := LoadTextEncoder(g.acc, g.cfg.TextEncoder, g.cfg.Tokenizer)
	if err != nil {
		return nil, nil, fmt.Errorf("loading the text encoder: %w", err)
	}
	defer enc.Close()
	prompts := []string{req.Prompt}
	if req.CFG != 1 {
		prompts = append(prompts, req.NegativePrompt)
	}
	out, err := enc.Encode(prompts...)
	if err != nil {
		return nil, nil, err
	}
	if len(out) > 1 {
		neg = out[1]
	}
	return out[0], neg, nil
}

// sample runs the DiT, in bf16 if it can. The VAE is fast enough in fp32.
func (g *Generator) sample(ctx context.Context, req diffusion.Request, txt, neg *array.AF32) (*array.AF32, error) {
	bf16 := !g.cfg.FP32 && diffusion.EnableBF16(g.acc)
	if bf16 {
		defer diffusion.DisableBF16(g.acc)
	}
	sigmas := Sigmas(float32(req.Shift), req.Steps)
	steps := len(sigmas) - 1
	report := func(i int) {
		req.Report(diffusion.Progress{Stage: diffusion.Sampling, Step: i, Steps: steps, BF16: bf16})
	}
	report(0)
	dit, err := LoadDiT(g.acc, g.cfg.DiT, Base)
	if err != nil {
		return nil, err
	}
	defer dit.Close()
	velocity := dit.Velocity(txt)
	if neg != nil {
		skip := g.cfg.UncondSkip
		if skip == nil {
			skip = DefaultUncondSkip
		}
		velocity = Guided(velocity, dit.Velocity(neg, skip...), float32(req.CFG))
	}
	latent, err := Sample(
		func(x *array.AF32, sigma float32) (*array.AF32, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			return velocity(x, sigma)
		},
		Noise(req.Seed, req.Width, req.Height),
		sigmas,
		func(i int) {
			if i > 0 {
				report(i)
			}
		})
	if err != nil {
		return nil, err
	}
	report(steps)
	return latent, nil
}

// Noise returns seeded Gaussian noise in the shape of the latent of an image
// of the given size, whose sides are multiples of 16: (128, height/16,
// width/16). The same seed gives the same noise, but not the pipeline's.
func Noise(seed uint64, width, height int) *array.AF32 {
	noise := array.MakeAF32(Base.LatentChannels, height/16, width/16)
	r := rand.New(rand.NewPCG(seed, 0))
	for i := range noise.V {
		noise.V[i] = float32(r.NormFloat64())
	}
	return noise
}

// Close implements diffusion.Generator. A Generator holds no models between
// calls of Generate, so there's nothing to free.
func (g *Generator) Close() {}
