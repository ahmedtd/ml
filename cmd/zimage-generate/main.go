// Command zimage-generate generates an image from a text prompt with
// Z-Image-Turbo, on the GPU, as ComfyUI's Z-Image-Turbo workflow does:
// CLIPTextEncode, ModelSamplingAuraFlow (shift 3), KSampler (res_multistep,
// simple, cfg 1), and VAEDecode.
//
//	go run ./cmd/zimage-generate -prompt "a red fox in the snow" -o fox.jpg
//
// -model is the model as Tongyi releases it, by default
// Tongyi-MAI/Z-Image-Turbo in the Hugging Face cache ("hf download
// Tongyi-MAI/Z-Image-Turbo"), or a directory with the same layout: its
// transformer, text_encoder and vae directories. It can also be ComfyUI's
// diffusion model, a .safetensors file with BF16, F16 or unscaled fp8
// (F8_E4M3) weights; the text encoder and VAE are then found as ComfyUI lays
// them out, next to the model's directory:
// ../text_encoders/qwen_3_4b.safetensors and ../vae/ae.safetensors.
// -text-encoder and -vae override where they're found. Each stage loads its
// model and frees it before the next.
//
// On GPUs with tensor cores, sampling multiplies matrices in bf16, which is
// many times faster; -fp32 turns that off.
//
// The image is written as a JPEG, or as a PNG if -o ends in .png.
//
// The noise is seeded, but not as ComfyUI seeds it, so the same seed gives a
// different image than ComfyUI's.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"time"

	"github.com/ahmedtd/ml/cmd/internal/imagegen"
	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/zimage"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

var (
	model    = flag.String("model", "Tongyi-MAI/Z-Image-Turbo", "the model's directory, its name in the Hugging Face cache, or ComfyUI's diffusion model .safetensors")
	textPath = flag.String("text-encoder", "", "the text encoder, Qwen3-4B: a directory or .safetensors file (default: -model's)")
	vaePath  = flag.String("vae", "", "the VAE: a directory or .safetensors file (default: -model's)")
	prompt   = flag.String("prompt", "", "the prompt (required)")
	size     = flag.String("size", "1024x1024", "image size, WIDTHxHEIGHT, multiples of 16")
	steps    = flag.Int("steps", zimage.DefaultSteps, "sampling steps")
	seed     = flag.Uint64("seed", 0, "noise seed (0: random)")
	shift    = flag.Float64("shift", zimage.DefaultShift, "schedule shift")
	out      = flag.String("o", "zimage.jpg", "output image: JPEG, or PNG if it ends in .png")
	fp32     = flag.Bool("fp32", false, "sample in fp32 even if the GPU has fast bf16 hardware (much slower)")
	quality  = flag.Int("quality", 95, "JPEG quality, 1 to 100")
)

// ditPath is the diffusion model's file or directory.
var ditPath string

func main() {
	flag.Parse()
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	if *prompt == "" {
		return fmt.Errorf("-prompt is required")
	}
	if *steps < 1 || *shift <= 0 || *quality < 1 || *quality > 100 {
		return fmt.Errorf("want -steps of at least 1, -shift above 0, and -quality from 1 to 100")
	}
	width, height, err := imagegen.ParseSize(*size)
	if err != nil {
		return err
	}
	var text, vae string
	if st, err := os.Stat(*model); err == nil && !st.IsDir() {
		// ComfyUI's layout: models/{diffusion_models,text_encoders,vae}.
		ditPath = *model
		modelsDir := filepath.Dir(filepath.Dir(*model))
		text = filepath.Join(modelsDir, "text_encoders", "qwen_3_4b.safetensors")
		vae = filepath.Join(modelsDir, "vae", "ae.safetensors")
	} else {
		dir, err := hfhub.Resolve(*model)
		if err != nil {
			return err
		}
		ditPath = filepath.Join(dir, "transformer")
		text = filepath.Join(dir, "text_encoder")
		vae = filepath.Join(dir, "vae")
	}
	if *textPath == "" {
		*textPath = text
	}
	if *vaePath == "" {
		*vaePath = vae
	}
	for _, p := range []string{ditPath, *textPath, *vaePath} {
		if _, err := os.Stat(p); err != nil {
			return err
		}
	}
	if *seed == 0 {
		*seed = rand.Uint64()
	}

	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		return err
	}
	defer acc.Close()
	start := time.Now()
	txt, err := encode(acc)
	if err != nil {
		return err
	}
	log.Printf("encoded in %v: %d tokens", time.Since(start).Round(time.Millisecond), txt.Shape[0])
	latent, err := sample(acc, txt, imagegen.Noise(*seed, width, height))
	if err != nil {
		return err
	}
	img, err := decode(acc, latent)
	if err != nil {
		return err
	}
	if err := imagegen.Write(*out, img, *quality); err != nil {
		return err
	}
	log.Printf("wrote %s in %v", *out, time.Since(start).Round(time.Second))
	return nil
}

func encode(acc *wgpuops.Accelerator) (*array.AF32, error) {
	enc, err := zimage.LoadTextEncoder(acc, *textPath)
	if err != nil {
		return nil, fmt.Errorf("loading the text encoder (it needs about 8 GB of free GPU memory): %w", err)
	}
	defer enc.Close()
	return enc.Encode(*prompt)
}

func sample(acc *wgpuops.Accelerator, txt, noise *array.AF32) (*array.AF32, error) {
	precision := "fp32"
	if !*fp32 && acc.SetBF16(true) {
		precision = "bf16"
		// The VAE is fast enough in fp32.
		defer acc.SetBF16(false)
	}
	dit, err := zimage.LoadDiT(acc, ditPath, zimage.Turbo)
	if err != nil {
		return nil, err
	}
	defer dit.Close()
	log.Printf("sampling %s in %s, %d steps, seed %d, shift %g", *size, precision, *steps, *seed, *shift)
	stepStart := time.Now()
	logStep := func(i int) {
		if i > 0 {
			log.Printf("step %d/%d took %v", i, *steps, time.Since(stepStart).Round(time.Millisecond))
		}
		stepStart = time.Now()
	}
	latent, err := zimage.Sample(dit.Velocity(txt), noise, zimage.Sigmas(float32(*shift), *steps), logStep)
	if err != nil {
		return nil, err
	}
	logStep(*steps)
	return latent, nil
}

func decode(acc *wgpuops.Accelerator, latent *array.AF32) (*array.AF32, error) {
	vae, err := flux.LoadVAE(acc, *vaePath, flux.FluxVAE)
	if err != nil {
		return nil, err
	}
	defer vae.Close()
	return vae.Decode(latent)
}
