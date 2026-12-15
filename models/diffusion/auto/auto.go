// Package auto loads a text-to-image model, whichever of the supported
// architectures it is, from its diffusion model's file or its directory.
package auto

import (
	"cmp"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/ahmedtd/ml/models/diffusion"
	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/mossimage"
	"github.com/ahmedtd/ml/models/zimage"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// The architectures that Load supports.
const (
	// Flux is Flux-dev and its finetunes.
	Flux = "flux"
	// ZImageTurbo is Z-Image-Turbo.
	ZImageTurbo = "zimage-turbo"
	// ZImageBase is Z-Image, which Z-Image-Turbo was distilled from.
	ZImageBase = "zimage-base"
	// MOSSImage is MOSS-Image-Base and MOSS-Image-SFT.
	MOSSImage = "moss-image"
)

// Options say where a model's other files are, if not where Load would look,
// and how it runs. Options that don't apply to the model are errors.
type Options struct {
	// Arch is the model's architecture, if not the one Arch finds.
	Arch string
	// TextEncoder is Z-Image's text encoder, Qwen3-4B, or MOSS-Image's,
	// Qwen3.5-9B: a directory or .safetensors file.
	TextEncoder string
	// CLIP and T5 are Flux's text encoders' .safetensors files.
	CLIP, T5 string
	// VAE is the VAE: a directory or .safetensors file.
	VAE string
	// LoRAs apply to a Flux model.
	LoRAs []LoRA
	// UncondSkip are the blocks of MOSS-Image that the negative prompt's
	// pass leaves out: mossimage.DefaultUncondSkip if nil, none if empty.
	UncondSkip []int
	// FP32 samples in fp32 even if the accelerator can multiply matrices
	// in bf16, which is many times faster.
	FP32 bool
}

// LoRA is a LoRA to apply, and how strongly.
type LoRA struct {
	// Path is the LoRA's file. A file name alone that isn't in the current
	// directory is looked for in ComfyUI's loras directory, next to the
	// model's.
	Path     string
	Strength float32
}

// Model is a text-to-image model on an accelerator.
type Model struct {
	diffusion.Generator
	// Arch is the model's architecture: Flux, ZImageTurbo, ZImageBase or
	// MOSSImage.
	Arch string
	// DiT is the diffusion model's file or directory.
	DiT string
	// LoRAs are the paths of the LoRAs that were found.
	LoRAs []string
}

// Arch returns the architecture of the diffusion model at path: a
// .safetensors file, whose tensor names tell, or a diffusers pipeline's
// directory, whose model_index.json does.
//
// Z-Image and Z-Image-Turbo have the same tensors, so they're told apart by
// how they're meant to be sampled: a directory's scheduler_config.json has a
// shift of 6 for Z-Image and 3 for Z-Image-Turbo. A file is taken for
// Z-Image-Turbo if its name says "turbo", and Z-Image otherwise, as ComfyUI
// names them (z_image_turbo_bf16.safetensors and z_image_bf16.safetensors).
func Arch(path string) (string, error) {
	st, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if st.IsDir() {
		data, err := os.ReadFile(filepath.Join(path, "model_index.json"))
		if err != nil {
			return "", err
		}
		var index struct {
			ClassName string `json:"_class_name"`
		}
		if err := json.Unmarshal(data, &index); err != nil {
			return "", fmt.Errorf("%s: %w", filepath.Join(path, "model_index.json"), err)
		}
		switch index.ClassName {
		case "ZImagePipeline":
			return zimageRelease(path)
		case "MOSSImagePipeline":
			return MOSSImage, nil
		}
		return "", fmt.Errorf("%s: pipeline %q isn't supported; ZImagePipeline and MOSSImagePipeline are (and Flux as a .safetensors file)", path, index.ClassName)
	}

	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	header, err := array.OpenSafeTensors(f)
	if err != nil {
		return "", fmt.Errorf("%s: %w", path, err)
	}
	for name := range header.Tensors {
		// ComfyUI's checkpoints may prefix the names with
		// "model.diffusion_model.".
		name = strings.TrimPrefix(name, "model.diffusion_model.")
		switch {
		case strings.HasPrefix(name, "img_in."):
			return Flux, nil
		case strings.HasPrefix(name, "cap_embedder."):
			if strings.Contains(strings.ToLower(filepath.Base(path)), "turbo") {
				return ZImageTurbo, nil
			}
			return ZImageBase, nil
		case strings.HasPrefix(name, "shared_block_modulation."):
			return "", fmt.Errorf("%s is MOSS-Image's transformer, which is supported as part of the release's directory (such as OpenMOSS-Team/MOSS-Image-Base), not alone", path)
		}
	}
	return "", fmt.Errorf("%s isn't a Flux or Z-Image diffusion model: it has neither img_in nor cap_embedder", path)
}

// zimageRelease tells which release a Z-Image pipeline's directory is, from
// its scheduler's shift.
func zimageRelease(dir string) (string, error) {
	name := filepath.Join(dir, "scheduler", "scheduler_config.json")
	data, err := os.ReadFile(name)
	if err != nil {
		return "", fmt.Errorf("telling Z-Image from Z-Image-Turbo: %w", err)
	}
	var sched struct {
		Shift float64 `json:"shift"`
	}
	if err := json.Unmarshal(data, &sched); err != nil {
		return "", fmt.Errorf("%s: %w", name, err)
	}
	switch sched.Shift {
	case 3:
		return ZImageTurbo, nil
	case 6:
		return ZImageBase, nil
	}
	return "", fmt.Errorf("%s: shift %g is neither Z-Image's (6) nor Z-Image-Turbo's (3); say which it is", name, sched.Shift)
}

// Load loads a text-to-image model to run on acc. name is
//
//   - the diffusion model's .safetensors file, Flux-dev's, Z-Image's or
//     Z-Image-Turbo's,
//     as ComfyUI has them; its other files are found as ComfyUI lays them
//     out, next to the file's directory: ../text_encoders/clip_l.safetensors
//     and ../text_encoders/t5xxl_fp16.safetensors for Flux,
//     ../text_encoders/qwen_3_4b.safetensors for Z-Image, and
//     ../vae/ae.safetensors.
//   - or a diffusers pipeline's directory, or its name in the Hugging Face
//     cache, which may be written with an "hf:" prefix, such as
//     Tongyi-MAI/Z-Image-Turbo or OpenMOSS-Team/MOSS-Image-Base (only
//     Z-Image and MOSS-Image are supported this way).
//
// opts may name the other files instead, and the architecture, if not the
// one Arch finds.
func Load(acc toolbox.Accelerator, name string, opts Options) (*Model, error) {
	var path string
	if st, err := os.Stat(name); err == nil && !st.IsDir() {
		path = name
	} else if path, err = hfhub.Resolve(strings.TrimPrefix(name, "hf:")); err != nil {
		return nil, err
	}
	arch := opts.Arch
	if arch == "" {
		var err error
		if arch, err = Arch(path); err != nil {
			return nil, err
		}
	}
	// ComfyUI's layout: models/{diffusion_models,text_encoders,vae,loras}.
	modelsDir := filepath.Dir(filepath.Dir(path))
	comfy := func(elem ...string) string {
		return filepath.Join(append([]string{modelsDir}, elem...)...)
	}
	m := &Model{Arch: arch, DiT: path}

	if arch != MOSSImage && opts.UncondSkip != nil {
		return nil, fmt.Errorf("%s isn't MOSS-Image, whose blocks the negative prompt's pass can skip", path)
	}
	switch arch {
	case Flux:
		if opts.TextEncoder != "" {
			return nil, fmt.Errorf("%s is Flux, whose text encoders are CLIP and T5, not one TextEncoder", path)
		}
		cfg := flux.GeneratorConfig{
			DiT:  path,
			CLIP: cmp.Or(opts.CLIP, comfy("text_encoders", "clip_l.safetensors")),
			T5:   cmp.Or(opts.T5, comfy("text_encoders", "t5xxl_fp16.safetensors")),
			VAE:  cmp.Or(opts.VAE, comfy("vae", "ae.safetensors")),
			FP32: opts.FP32,
		}
		if err := exist(cfg.CLIP, cfg.T5, cfg.VAE); err != nil {
			return nil, err
		}
		for _, l := range opts.LoRAs {
			p := l.Path
			if _, err := os.Stat(p); err != nil && filepath.Base(p) == p {
				p = filepath.Join(modelsDir, "loras", p)
			}
			lora, err := flux.LoadLoRA(p, l.Strength, flux.Dev)
			if err != nil {
				return nil, err
			}
			cfg.LoRAs = append(cfg.LoRAs, lora)
			m.LoRAs = append(m.LoRAs, p)
		}
		m.Generator = flux.NewGenerator(acc, cfg)

	case ZImageTurbo, ZImageBase:
		if opts.CLIP != "" || opts.T5 != "" {
			return nil, fmt.Errorf("%s is Z-Image, whose text encoder is Qwen3-4B, not CLIP or T5", path)
		}
		if len(opts.LoRAs) > 0 {
			return nil, fmt.Errorf("LoRAs for Z-Image aren't supported")
		}
		cfg := zimage.GeneratorConfig{Release: zimage.TurboRelease, DiT: path, FP32: opts.FP32}
		if arch == ZImageBase {
			cfg.Release = zimage.BaseRelease
		}
		if !isDir(path) {
			cfg.TextEncoder = cmp.Or(opts.TextEncoder, comfy("text_encoders", "qwen_3_4b.safetensors"))
			cfg.VAE = cmp.Or(opts.VAE, comfy("vae", "ae.safetensors"))
		} else {
			// The diffusers release's layout.
			cfg.DiT = filepath.Join(path, "transformer")
			cfg.TextEncoder = cmp.Or(opts.TextEncoder, filepath.Join(path, "text_encoder"))
			cfg.VAE = cmp.Or(opts.VAE, filepath.Join(path, "vae"))
		}
		if err := exist(cfg.DiT, cfg.TextEncoder, cfg.VAE); err != nil {
			return nil, err
		}
		m.DiT = cfg.DiT
		m.Generator = zimage.NewGenerator(acc, cfg)

	case MOSSImage:
		if !isDir(path) {
			return nil, fmt.Errorf("%s: MOSS-Image is supported as the release's directory, not a file", path)
		}
		if opts.CLIP != "" || opts.T5 != "" {
			return nil, fmt.Errorf("%s is MOSS-Image, whose text encoder is Qwen3.5-9B, not CLIP or T5", path)
		}
		if len(opts.LoRAs) > 0 {
			return nil, fmt.Errorf("LoRAs for MOSS-Image aren't supported")
		}
		cfg := mossimage.GeneratorConfig{
			DiT:         filepath.Join(path, "transformer"),
			TextEncoder: cmp.Or(opts.TextEncoder, filepath.Join(path, "text_encoder")),
			VAE:         cmp.Or(opts.VAE, filepath.Join(path, "vae")),
			UncondSkip:  opts.UncondSkip,
			FP32:        opts.FP32,
		}
		cfg.Tokenizer = mossimage.TokenizerPath(path)
		if opts.TextEncoder != "" {
			cfg.Tokenizer = mossimage.TokenizerPath(opts.TextEncoder)
		}
		if err := exist(cfg.DiT, cfg.TextEncoder, cfg.Tokenizer, cfg.VAE); err != nil {
			return nil, err
		}
		m.DiT = cfg.DiT
		m.Generator = mossimage.NewGenerator(acc, cfg)

	default:
		return nil, fmt.Errorf("architecture %q isn't supported; %s, %s, %s and %s are", arch, Flux, ZImageTurbo, ZImageBase, MOSSImage)
	}
	return m, nil
}

func isDir(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.IsDir()
}

// exist returns an error if any of paths doesn't exist.
func exist(paths ...string) error {
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			return err
		}
	}
	return nil
}
