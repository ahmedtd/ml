// Command image-generate generates an image from a text prompt on the GPU,
// with Flux-dev, Z-Image or Z-Image-Turbo, as ComfyUI's workflows for them
// do, or with MOSS-Image, as its release's pipeline does.
//
//	go run ./cmd/image-generate -prompt "a red fox in the snow" -o fox.jpg
//	go run ./cmd/image-generate -model .../flux1-dev.safetensors \
//		-prompt "a red fox in the snow" -o fox.jpg
//
// -model is the diffusion model. It's one of:
//
//   - A diffusers pipeline's directory, or its name in the Hugging Face cache
//     ("hf download Tongyi-MAI/Z-Image-Turbo"), such as
//     Tongyi-MAI/Z-Image-Turbo, the default, Tongyi-MAI/Z-Image, or
//     OpenMOSS-Team/MOSS-Image-Base (or -SFT). Only Z-Image and MOSS-Image are
//     supported this way. Its transformer, text_encoder and vae directories
//     are used (and MOSS-Image's tokenizer).
//   - ComfyUI's diffusion model, a .safetensors file with BF16, F16 or
//     unscaled fp8 (F8_E4M3) weights: Flux-dev, a finetune of it, Z-Image or
//     Z-Image-Turbo. Its tensors tell which. Its text encoders and VAE are
//     found as ComfyUI lays them out, next to the model's directory:
//     ../text_encoders/clip_l.safetensors and
//     ../text_encoders/t5xxl_fp16.safetensors for Flux,
//     ../text_encoders/qwen_3_4b.safetensors for Z-Image, and
//     ../vae/ae.safetensors.
//
// Z-Image and Z-Image-Turbo have the same tensors: a directory's scheduler
// tells them apart, and a file is taken for Z-Image-Turbo if its name says
// "turbo". -arch (flux, zimage-turbo or zimage-base) says which instead.
//
// -clip and -t5 (Flux), -text-encoder (Z-Image, MOSS-Image) and -vae override where
// those are found. Each stage loads its model and frees it before the next:
// they don't all fit in GPU memory at once.
//
// -steps, -shift, -cfg and -guidance default to the model's: for Flux-dev, 20
// steps, ModelSamplingFlux's shift for the size and distilled guidance 3.5;
// for Z-Image-Turbo, 8 steps, shift 3 and no CFG; for Z-Image, 25 steps,
// shift 3 and CFG 4; for MOSS-Image, 50 steps, shift 5 and CFG 3. -cfg is
// classifier-free guidance, which runs the model twice a step, on the prompt
// and on -negative-prompt; Flux doesn't support it, and Z-Image and MOSS-Image
// have no distilled guidance. MOSS-Image's schedule snaps its noise levels to
// those it was trained on, which can leave fewer than -steps.
//
// For MOSS-Image, -uncond-skip lists the blocks (from 0) that the negative
// prompt's pass leaves out, which is a form of skip-layer guidance: 22 by
// default, as the release's pipeline does, or "none".
//
// -lora applies a LoRA to a Flux model, and can be repeated. Its value is a
// file, or the name of one in ../loras from the model's directory, optionally
// followed by a colon and a strength (1 by default): -lora
// style.safetensors:0.8. As with ComfyUI's LoraLoader, it applies to the
// diffusion model and, if the LoRA has changes for it, CLIP-L.
//
// -enhance rewrites the prompt first, with Z-Image's prompt enhancer (the
// instructions of its Hugging Face spaces, translated from Chinese; see
// zimage.Enhance), into a detailed visual description, which is what's
// generated. The space uses Qwen3-Max through Alibaba's API; here, -enhancer
// is a chat model as cmd/chat's -model takes it, google/gemma-4-12B-it by
// default. It runs on the GPU, and is freed before the image's models load.
// The rewrite is seeded by -seed, and logged.
//
// -accelerator picks where it runs; by default, Vulkan if it works, then
// WebGPU, then the CPU. On Vulkan, with a GPU that has tensor cores,
// sampling multiplies matrices in bf16, which is many times faster; -fp32
// turns that off. See vkops.Accelerator.SetBF16.
//
// The image is written as a JPEG, or as a PNG if -o ends in .png.
//
// The noise is seeded, but not as ComfyUI seeds it, so the same seed gives a
// different image than ComfyUI's.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"github.com/ahmedtd/ml/cmd/internal/accel"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"log"
	"math/rand/v2"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ahmedtd/ml/models/diffusion"
	"github.com/ahmedtd/ml/models/diffusion/auto"
	llmauto "github.com/ahmedtd/ml/models/llm/auto"
	"github.com/ahmedtd/ml/models/zimage"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

var (
	model    = flag.String("model", "Tongyi-MAI/Z-Image-Turbo", "the diffusion model: a .safetensors file, a diffusers directory, or its name in the Hugging Face cache")
	clipPath = flag.String("clip", "", "Flux's CLIP-L .safetensors (default: ../text_encoders/clip_l.safetensors from -model's directory)")
	t5Path   = flag.String("t5", "", "Flux's T5-XXL .safetensors (default: ../text_encoders/t5xxl_fp16.safetensors from -model's directory)")
	textPath = flag.String("text-encoder", "", "Z-Image's text encoder, Qwen3-4B, or MOSS-Image's, Qwen3.5-9B: a directory or .safetensors file (default: -model's)")
	vaePath  = flag.String("vae", "", "the VAE: a directory or .safetensors file (default: -model's)")
	prompt   = flag.String("prompt", "", "the prompt (required); for Flux, in ComfyUI's syntax (\"(text:1.2)\" weights text)")
	t5Prompt = flag.String("t5-prompt", "", "a different prompt for Flux's T5-XXL (default: -prompt)")
	negative = flag.String("negative-prompt", "", "what the image shouldn't be like, with -cfg other than 1")
	arch     = flag.String("arch", "", "the model's architecture, flux, zimage-turbo, zimage-base or moss-image (default: from its files)")
	skip     = flag.String("uncond-skip", "", "MOSS-Image's blocks to leave out of the negative prompt's pass, comma-separated, or none (default: 22)")
	size     = flag.String("size", "1024x1024", "image size, WIDTHxHEIGHT, multiples of 16")
	steps    = flag.Int("steps", 0, "sampling steps (default: the model's)")
	shift    = flag.Float64("shift", 0, "schedule shift (default: the model's)")
	cfg      = flag.Float64("cfg", 0, "classifier-free guidance scale; 1 is none (default: the model's)")
	guidance = flag.Float64("guidance", 0, "Flux's distilled guidance, FluxGuidance (default: 3.5)")
	seed     = flag.Uint64("seed", 0, "noise seed (0: random)")
	out      = flag.String("o", "image.jpg", "output image: JPEG, or PNG if it ends in .png")
	fp32     = flag.Bool("fp32", false, "sample (and enhance the prompt) in fp32 even if the GPU has fast bf16 hardware (much slower)")
	quality  = flag.Int("quality", 95, "JPEG quality, 1 to 100")
	enhance  = flag.Bool("enhance", false, "rewrite the prompt with Z-Image's prompt enhancer first")
	enhancer = flag.String("enhancer", "google/gemma-4-12B-it", "the chat model for -enhance, as cmd/chat's -model")
	loras    []auto.LoRA

	accelerator = accel.Flag(nil)
)

func main() {
	flag.Func("lora", "a LoRA to apply to Flux, FILE or FILE:STRENGTH; a file name alone is also looked for in ../loras from -model's directory (repeatable)", func(s string) error {
		loras = append(loras, parseLoRA(s))
		return nil
	})
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx); err != nil {
		log.Fatal(err)
	}
}

// parseLoRA parses a -lora argument, FILE or FILE:STRENGTH.
func parseLoRA(s string) auto.LoRA {
	if i := strings.LastIndexByte(s, ':'); i >= 0 {
		if v, err := strconv.ParseFloat(s[i+1:], 32); err == nil {
			return auto.LoRA{Path: s[:i], Strength: float32(v)}
		}
	}
	return auto.LoRA{Path: s, Strength: 1}
}

func run(ctx context.Context) error {
	if *prompt == "" {
		return fmt.Errorf("-prompt is required")
	}
	if *quality < 1 || *quality > 100 {
		return fmt.Errorf("bad -quality %d: want 1 to 100", *quality)
	}
	width, height, err := parseSize(*size)
	if err != nil {
		return err
	}
	if *seed == 0 {
		*seed = rand.Uint64()
	}

	uncondSkip, err := parseSkip(*skip)
	if err != nil {
		return err
	}
	acc, closeAcc, desc, err := accel.Open(*accelerator, log.Printf)
	if err != nil {
		return err
	}
	defer closeAcc()
	log.Printf("running on %s", desc)
	m, err := auto.Load(acc, *model, auto.Options{
		UncondSkip:  uncondSkip,
		Arch:        *arch,
		TextEncoder: *textPath,
		CLIP:        *clipPath,
		T5:          *t5Path,
		VAE:         *vaePath,
		LoRAs:       loras,
		FP32:        *fp32,
	})
	if err != nil {
		return err
	}
	defer m.Close()
	for _, l := range m.LoRAs {
		log.Printf("using LoRA %s", l)
	}
	if *enhance {
		if *prompt, err = enhancePrompt(ctx, acc, *prompt); err != nil {
			return fmt.Errorf("enhancing the prompt: %w", err)
		}
	}

	start := time.Now()
	stageStart := start
	req := m.Defaults(diffusion.Request{
		Prompt:         *prompt,
		T5Prompt:       *t5Prompt,
		NegativePrompt: *negative,
		Width:          width,
		Height:         height,
		Steps:          *steps,
		Shift:          *shift,
		CFG:            *cfg,
		Guidance:       *guidance,
		Seed:           *seed,
		Progress: func(p diffusion.Progress) {
			elapsed := time.Since(stageStart).Round(time.Millisecond)
			stageStart = time.Now()
			switch {
			case p.Stage == diffusion.Encoding:
				log.Printf("encoding the prompt")
			case p.Stage == diffusion.Sampling && p.Step == 0:
				log.Printf("encoded in %v", elapsed)
				precision := "fp32"
				if p.BF16 {
					precision = "bf16"
				}
				log.Printf("sampling in %s", precision)
			case p.Stage == diffusion.Sampling:
				log.Printf("step %d/%d took %v", p.Step, p.Steps, elapsed)
			case p.Stage == diffusion.Decoding:
				log.Printf("decoding")
			}
		},
	})
	settings := fmt.Sprintf("%d steps, seed %d, shift %.4g", req.Steps, req.Seed, req.Shift)
	if req.CFG != 1 {
		settings += fmt.Sprintf(", CFG %g", req.CFG)
	}
	if req.Guidance != 0 {
		settings += fmt.Sprintf(", guidance %g", req.Guidance)
	}
	log.Printf("generating %dx%d with %s (%s): %s", width, height, m.DiT, m.Arch, settings)

	img, err := m.Generate(ctx, req)
	if err != nil {
		return err
	}
	if err := write(*out, img, *quality); err != nil {
		return err
	}
	log.Printf("wrote %s in %v", *out, time.Since(start).Round(time.Second))
	return nil
}

// enhancePrompt rewrites prompt with Z-Image's prompt enhancer, on -enhancer,
// which it frees before returning.
func enhancePrompt(ctx context.Context, acc toolbox.Accelerator, prompt string) (string, error) {
	start := time.Now()
	lm, err := llmauto.Load(acc, *enhancer, llmauto.Options{MaxContext: 4096, FP32: *fp32})
	if err != nil {
		return "", err
	}
	defer lm.Close()
	log.Printf("loaded %s (%s) in %v; enhancing the prompt", lm.Dir, lm.Arch, time.Since(start).Round(time.Millisecond))
	start = time.Now()
	sampler := zimage.EnhancerSampler
	sampler.Rand = rand.New(rand.NewPCG(*seed, 1))
	enhanced, err := zimage.Enhance(ctx, lm, prompt, sampler, nil)
	if err != nil {
		return "", err
	}
	log.Printf("enhanced the prompt in %v:\n%s", time.Since(start).Round(time.Millisecond), enhanced)
	return enhanced, nil
}

// parseSkip parses -uncond-skip: nil if it's empty, for the model's default.
func parseSkip(s string) ([]int, error) {
	switch s {
	case "":
		return nil, nil
	case "none":
		return []int{}, nil
	}
	blocks := []int{}
	for _, f := range strings.Split(s, ",") {
		i, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || i < 0 {
			return nil, fmt.Errorf("bad -uncond-skip %q: want block numbers, comma-separated, or none", s)
		}
		blocks = append(blocks, i)
	}
	return blocks, nil
}

// parseSize parses an image size, WIDTHxHEIGHT. Both must be multiples of 16:
// the VAE's 8, times the 2 x 2 patches of the diffusion models.
func parseSize(s string) (w, h int, err error) {
	ws, hs, ok := strings.Cut(s, "x")
	if ok {
		w, err = strconv.Atoi(ws)
		if err == nil {
			h, err = strconv.Atoi(hs)
		}
	}
	if !ok || err != nil || w < 16 || h < 16 || w%16 != 0 || h%16 != 0 {
		return 0, 0, fmt.Errorf("bad -size %q: want WIDTHxHEIGHT, multiples of 16", s)
	}
	return w, h, nil
}

// write writes an image (H, W, 3) with values in [0, 1] as a PNG if path
// ends in .png, and otherwise as a JPEG of the given quality. It converts to
// 8 bits as ComfyUI's SaveImage does (truncating 255x).
func write(path string, a *array.AF32, quality int) error {
	h, w := a.Shape[0], a.Shape[1]
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			p := a.V[(y*w+x)*3:]
			b := func(v float32) uint8 { return uint8(min(max(255*v, 0), 255)) }
			img.SetNRGBA(x, y, color.NRGBA{b(p[0]), b(p[1]), b(p[2]), 255})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	var err2 error
	if strings.EqualFold(filepath.Ext(path), ".png") {
		err2 = png.Encode(f, img)
	} else {
		err2 = jpeg.Encode(f, img, &jpeg.Options{Quality: quality})
	}
	return errors.Join(err2, f.Close())
}
