package flux

import (
	"context"
	"fmt"

	"github.com/ahmedtd/ml/models/diffusion"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// Defaults of a Generator's requests, as in ComfyUI's Flux-dev workflow.
const (
	DefaultSteps    = 20
	DefaultGuidance = 3.5
)

// GeneratorConfig is where a Generator's models are, and how it runs them.
type GeneratorConfig struct {
	// DiT is the diffusion model: Flux-dev, or a finetune of it (see
	// LoadDiT).
	DiT string
	// CLIP and T5 are the text encoders' files (see LoadTextEncoders).
	CLIP, T5 string
	// VAE is the VAE's file (see LoadVAE).
	VAE string
	// LoRAs apply to the diffusion model and, where they have changes for
	// it, CLIP-L, as ComfyUI's LoraLoader does.
	LoRAs []*LoRA
	// FP32 samples in fp32 even if the accelerator can multiply matrices in
	// bf16, which is many times faster.
	FP32 bool
}

// Generator is a diffusion.Generator that runs Flux-dev as ComfyUI's default
// workflow does: CLIPTextEncodeFlux with FluxGuidance, ModelSamplingFlux,
// KSampler (euler, simple, cfg 1), and VAEDecode. It loads each model when its
// stage begins and frees it when it ends: T5-XXL and the DiT don't fit in GPU
// memory together.
type Generator struct {
	acc toolbox.Accelerator
	cfg GeneratorConfig
}

var _ diffusion.Generator = (*Generator)(nil)

// NewGenerator returns a Generator of the models that cfg names, on acc.
func NewGenerator(acc toolbox.Accelerator, cfg GeneratorConfig) *Generator {
	return &Generator{acc: acc, cfg: cfg}
}

// Defaults implements diffusion.Generator: 20 steps, guidance 3.5, no CFG, and
// ModelSamplingFlux's shift for the size.
func (g *Generator) Defaults(req diffusion.Request) diffusion.Request {
	if req.Steps == 0 {
		req.Steps = DefaultSteps
	}
	if req.Guidance == 0 {
		req.Guidance = DefaultGuidance
	}
	if req.CFG == 0 {
		req.CFG = 1
	}
	if req.Shift == 0 && req.Width > 0 && req.Height > 0 {
		req.Shift = Shift(req.Width, req.Height, DefaultMaxShift, DefaultBaseShift)
	}
	return req
}

// Generate implements diffusion.Generator. Flux-dev is guided by
// req.Guidance; classifier-free guidance, and so a negative prompt, isn't
// supported.
func (g *Generator) Generate(ctx context.Context, req diffusion.Request) (*array.AF32, error) {
	req = g.Defaults(req)
	if err := req.Check(); err != nil {
		return nil, err
	}
	if req.CFG != 1 {
		return nil, fmt.Errorf("classifier-free guidance (CFG %g) isn't supported for Flux; its distilled guidance is", req.CFG)
	}
	if req.T5Prompt == "" {
		req.T5Prompt = req.Prompt
	}

	req.Report(diffusion.Progress{Stage: diffusion.Encoding})
	cond, err := g.encode(req)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	latent, err := g.sample(ctx, req, cond)
	if err != nil {
		return nil, err
	}

	req.Report(diffusion.Progress{Stage: diffusion.Decoding})
	vae, err := LoadVAE(g.acc, g.cfg.VAE, FluxVAE)
	if err != nil {
		return nil, err
	}
	defer vae.Close()
	return vae.Decode(latent)
}

// encode computes the conditioning on the GPU. T5-XXL needs about 10 GB of
// it. (The CPU backend is single-threaded, and takes over 10 minutes.)
func (g *Generator) encode(req diffusion.Request) (*Conditioning, error) {
	enc, err := LoadTextEncoders(g.acc, g.cfg.CLIP, g.cfg.T5, g.cfg.LoRAs...)
	if err != nil {
		return nil, fmt.Errorf("loading the text encoders (T5-XXL needs about 10 GB of free GPU memory): %w", err)
	}
	defer enc.Close()
	return enc.Encode(req.Prompt, req.T5Prompt, float32(req.Guidance))
}

// sample runs the DiT, in bf16 if it can, as ComfyUI does. The other models
// are fast enough in fp32.
func (g *Generator) sample(ctx context.Context, req diffusion.Request, cond *Conditioning) (*array.AF32, error) {
	bf16 := !g.cfg.FP32 && diffusion.EnableBF16(g.acc)
	if bf16 {
		defer diffusion.DisableBF16(g.acc)
	}
	report := func(i int) {
		req.Report(diffusion.Progress{Stage: diffusion.Sampling, Step: i, Steps: req.Steps, BF16: bf16})
	}
	report(0)
	dit, err := LoadDiT(g.acc, g.cfg.DiT, Dev)
	if err != nil {
		return nil, err
	}
	defer dit.Close()
	if err := dit.SetLoRAs(g.cfg.LoRAs...); err != nil {
		return nil, err
	}
	velocity := dit.Velocity(cond.Txt, cond.Vec, cond.Guidance)
	latent, err := SampleEuler(
		func(x *array.AF32, sigma float32) (*array.AF32, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			return velocity(x, sigma)
		},
		FluxVAE.Noise(req.Seed, req.Width, req.Height),
		Sigmas(req.Shift, req.Steps),
		FluxVAE,
		func(i int, _ *array.AF32) {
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
