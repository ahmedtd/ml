package zimage

import (
	"context"
	"fmt"

	"github.com/ahmedtd/ml/models/diffusion"
	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// GeneratorConfig is where a Generator's models are, and how it runs them.
type GeneratorConfig struct {
	// DiT is the diffusion model: ComfyUI's file or the release's
	// transformer directory (see LoadDiT).
	DiT string
	// TextEncoder is Qwen3-4B, a directory or file (see LoadTextEncoder).
	TextEncoder string
	// VAE is the Flux VAE, a directory or file (see flux.LoadVAE).
	VAE string
	// FP32 samples in fp32 even if the accelerator can multiply matrices in
	// bf16, which is many times faster.
	FP32 bool
}

// Generator is a diffusion.Generator that runs Z-Image-Turbo as ComfyUI's
// workflow does: CLIPTextEncode, ModelSamplingAuraFlow, KSampler
// (res_multistep, simple, cfg 1), and VAEDecode. It loads each model when its
// stage begins and frees it when it ends.
type Generator struct {
	acc toolbox.Accelerator
	cfg GeneratorConfig
}

var _ diffusion.Generator = (*Generator)(nil)

// NewGenerator returns a Generator of the models that cfg names, on acc.
func NewGenerator(acc toolbox.Accelerator, cfg GeneratorConfig) *Generator {
	return &Generator{acc: acc, cfg: cfg}
}

// Defaults implements diffusion.Generator: DefaultSteps and DefaultShift.
func (g *Generator) Defaults(req diffusion.Request) diffusion.Request {
	if req.Steps == 0 {
		req.Steps = DefaultSteps
	}
	if req.Shift == 0 {
		req.Shift = DefaultShift
	}
	return req
}

// Generate implements diffusion.Generator. Z-Image has one text encoder and no
// guidance, so req.T5Prompt and req.Guidance must be zero.
func (g *Generator) Generate(ctx context.Context, req diffusion.Request) (*array.AF32, error) {
	req = g.Defaults(req)
	if err := req.Check(); err != nil {
		return nil, err
	}
	if req.T5Prompt != "" {
		return nil, fmt.Errorf("Z-Image has no T5 encoder for a T5 prompt")
	}
	if req.Guidance != 0 {
		return nil, fmt.Errorf("Z-Image-Turbo has no guidance")
	}

	req.Report(diffusion.Progress{Stage: diffusion.Encoding})
	txt, err := g.encode(req.Prompt)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	latent, err := g.sample(ctx, req, txt)
	if err != nil {
		return nil, err
	}

	req.Report(diffusion.Progress{Stage: diffusion.Decoding})
	vae, err := flux.LoadVAE(g.acc, g.cfg.VAE, flux.FluxVAE)
	if err != nil {
		return nil, err
	}
	defer vae.Close()
	return vae.Decode(latent)
}

func (g *Generator) encode(prompt string) (*array.AF32, error) {
	enc, err := LoadTextEncoder(g.acc, g.cfg.TextEncoder)
	if err != nil {
		return nil, fmt.Errorf("loading the text encoder (it needs about 8 GB of free GPU memory): %w", err)
	}
	defer enc.Close()
	return enc.Encode(prompt)
}

// sample runs the DiT, in bf16 if it can. The VAE is fast enough in fp32.
func (g *Generator) sample(ctx context.Context, req diffusion.Request, txt *array.AF32) (*array.AF32, error) {
	bf16 := !g.cfg.FP32 && diffusion.EnableBF16(g.acc)
	if bf16 {
		defer diffusion.DisableBF16(g.acc)
	}
	report := func(i int) {
		req.Report(diffusion.Progress{Stage: diffusion.Sampling, Step: i, Steps: req.Steps, BF16: bf16})
	}
	report(0)
	dit, err := LoadDiT(g.acc, g.cfg.DiT, Turbo)
	if err != nil {
		return nil, err
	}
	defer dit.Close()
	velocity := dit.Velocity(txt)
	latent, err := Sample(
		func(x *array.AF32, sigma float32) (*array.AF32, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			return velocity(x, sigma)
		},
		flux.FluxVAE.Noise(req.Seed, req.Width, req.Height),
		Sigmas(float32(req.Shift), req.Steps),
		func(i int) {
			if i > 0 {
				report(i)
			}
		})
	if err != nil {
		return nil, err
	}
	report(req.Steps)
	return latent, nil
}

// Close implements diffusion.Generator. A Generator holds no models between
// calls of Generate, so there's nothing to free.
func (g *Generator) Close() {}
