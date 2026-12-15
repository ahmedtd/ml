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
	// Release is the model's release, TurboRelease or BaseRelease, whose
	// workflow gives the requests' defaults.
	Release Release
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

// Generator is a diffusion.Generator that runs Z-Image or Z-Image-Turbo as
// ComfyUI's workflows do: CLIPTextEncode for the prompt and, with CFG, the
// negative prompt; ModelSamplingAuraFlow; KSampler (res_multistep, simple);
// and VAEDecode. It loads each model when its stage begins and frees it when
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

// Defaults implements diffusion.Generator: the release's steps and CFG, and
// DefaultShift.
func (g *Generator) Defaults(req diffusion.Request) diffusion.Request {
	if req.Steps == 0 {
		req.Steps = g.cfg.Release.Steps
	}
	if req.CFG == 0 {
		req.CFG = g.cfg.Release.CFG
	}
	if req.Shift == 0 {
		req.Shift = DefaultShift
	}
	return req
}

// Generate implements diffusion.Generator. Z-Image has one text encoder and no
// distilled guidance, so req.T5Prompt and req.Guidance must be zero.
func (g *Generator) Generate(ctx context.Context, req diffusion.Request) (*array.AF32, error) {
	req = g.Defaults(req)
	if err := req.Check(); err != nil {
		return nil, err
	}
	if req.T5Prompt != "" {
		return nil, fmt.Errorf("Z-Image has no T5 encoder for a T5 prompt")
	}
	if req.Guidance != 0 {
		return nil, fmt.Errorf("Z-Image has no distilled guidance; its classifier-free guidance is CFG")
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
	vae, err := flux.LoadVAE(g.acc, g.cfg.VAE, flux.FluxVAE)
	if err != nil {
		return nil, err
	}
	defer vae.Close()
	return vae.Decode(latent)
}

// encode encodes the prompt and, if there's guidance, the negative prompt;
// neg is nil if there isn't.
func (g *Generator) encode(req diffusion.Request) (txt, neg *array.AF32, err error) {
	enc, err := LoadTextEncoder(g.acc, g.cfg.TextEncoder)
	if err != nil {
		return nil, nil, fmt.Errorf("loading the text encoder (it needs about 8 GB of free GPU memory): %w", err)
	}
	defer enc.Close()
	if txt, err = enc.Encode(req.Prompt); err != nil {
		return nil, nil, err
	}
	if req.CFG != 1 {
		if neg, err = enc.Encode(req.NegativePrompt); err != nil {
			return nil, nil, fmt.Errorf("the negative prompt: %w", err)
		}
	}
	return txt, neg, nil
}

// sample runs the DiT, in bf16 if it can. The VAE is fast enough in fp32.
func (g *Generator) sample(ctx context.Context, req diffusion.Request, txt, neg *array.AF32) (*array.AF32, error) {
	bf16 := !g.cfg.FP32 && diffusion.EnableBF16(g.acc)
	if bf16 {
		defer diffusion.DisableBF16(g.acc)
	}
	report := func(i int) {
		req.Report(diffusion.Progress{Stage: diffusion.Sampling, Step: i, Steps: req.Steps, BF16: bf16})
	}
	report(0)
	dit, err := LoadDiT(g.acc, g.cfg.DiT, g.cfg.Release.DiT)
	if err != nil {
		return nil, err
	}
	defer dit.Close()
	velocity := dit.Velocity(txt)
	if neg != nil {
		velocity = Guided(velocity, dit.Velocity(neg), float32(req.CFG))
	}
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

// Guided returns classifier-free guidance of cond away from uncond with the
// given scale: uncond + scale*(cond - uncond), as ComfyUI's cfg_function. It
// runs cond and then uncond, each once a step. (ComfyUI combines the denoised
// latents, x - sigma*v, which is the same up to rounding.)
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
		if len(c.V) != len(u.V) {
			return nil, fmt.Errorf("the prompt's velocity is %v, the negative prompt's %v", c.Shape, u.Shape)
		}
		out := array.MakeAF32(c.Shape...)
		for i, ci := range c.V {
			out.V[i] = u.V[i] + scale*(ci-u.V[i])
		}
		return out, nil
	}
}

// Close implements diffusion.Generator. A Generator holds no models between
// calls of Generate, so there's nothing to free.
func (g *Generator) Close() {}
