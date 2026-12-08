// Command flux-generate generates an image from a text prompt with Flux-dev,
// on the GPU, as ComfyUI's default Flux-dev workflow does: CLIPTextEncodeFlux
// with FluxGuidance, ModelSamplingFlux, KSampler (euler, simple, cfg 1), and
// VAEDecode.
//
//	go run ./cmd/flux-generate -model .../flux1-dev.safetensors \
//		-prompt "a red fox in the snow" -o fox.jpg
//
// -model is the diffusion model: a Flux-dev checkpoint, or a finetune
// of it, with BF16, F16 or unscaled fp8 (F8_E4M3) weights. The text
// encoders and the VAE are -clip, -t5 and -vae; by default they're found as
// ComfyUI lays them out, next to the model's directory:
// ../text_encoders/clip_l.safetensors, ../text_encoders/t5xxl_fp16.safetensors
// and ../vae/ae.safetensors. The models don't all fit in GPU memory at
// once, so each stage loads its model and frees it before the next.
//
// -lora applies a LoRA, and can be repeated. Its value is a file, or the name
// of one in ../loras from the model's directory, optionally followed by a colon
// and a strength (1 by default): -lora style.safetensors:0.8. As with
// ComfyUI's LoraLoader, it applies to the diffusion model and, if the LoRA has
// changes for it, CLIP-L.
//
// On GPUs with tensor cores, sampling multiplies matrices in bf16, which is
// many times faster; -fp32 turns that off. See wgpuops.Accelerator.SetBF16.
//
// The image is written as a JPEG, or as a PNG if -o ends in .png.
//
// The noise is seeded, but not as ComfyUI seeds it, so the same seed gives a
// different image than ComfyUI's.
package main

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

func main() {
	var (
		model    = flag.String("model", "", "the diffusion model, a Flux-dev .safetensors file (required)")
		clipPath = flag.String("clip", "", "CLIP-L .safetensors (default: ../text_encoders/clip_l.safetensors from -model's directory)")
		t5Path   = flag.String("t5", "", "T5-XXL .safetensors (default: ../text_encoders/t5xxl_fp16.safetensors from -model's directory)")
		vaePath  = flag.String("vae", "", "VAE .safetensors (default: ../vae/ae.safetensors from -model's directory)")
		prompt   = flag.String("prompt", "", "the prompt, in ComfyUI's syntax (\"(text:1.2)\" weights text)")
		t5Prompt = flag.String("t5-prompt", "", "a different prompt for T5-XXL (default: -prompt)")
		size     = flag.String("size", "1024x1024", "image size, WIDTHxHEIGHT, multiples of 16")
		steps    = flag.Int("steps", 20, "sampling steps")
		guidance = flag.Float64("guidance", 3.5, "distilled guidance (FluxGuidance)")
		seed     = flag.Uint64("seed", 0, "noise seed (0: random)")
		shift    = flag.Float64("shift", 0, "schedule shift (default: ModelSamplingFlux's, from the size)")
		out      = flag.String("o", "flux.jpg", "output image: JPEG, or PNG if it ends in .png")
		fp32     = flag.Bool("fp32", false, "sample in fp32 even if the GPU has fast bf16 hardware (much slower)")
		quality  = flag.Int("quality", 95, "JPEG quality, 1 to 100")
	)
	var loraArgs []string
	flag.Func("lora", "a LoRA to apply, FILE or FILE:STRENGTH; a file name alone is also looked for in ../loras from -model's directory (repeatable)", func(s string) error {
		loraArgs = append(loraArgs, s)
		return nil
	})
	flag.Parse()
	if *model == "" {
		log.Fatal("-model is required: the diffusion model's .safetensors file")
	}
	// ComfyUI's layout: models/{diffusion_models,text_encoders,vae}.
	modelsDir := filepath.Dir(filepath.Dir(*model))
	orDefault := func(p *string, rel ...string) {
		if *p == "" {
			*p = filepath.Join(append([]string{modelsDir}, rel...)...)
		}
	}
	orDefault(clipPath, "text_encoders", "clip_l.safetensors")
	orDefault(t5Path, "text_encoders", "t5xxl_fp16.safetensors")
	orDefault(vaePath, "vae", "ae.safetensors")
	for _, p := range []string{*model, *clipPath, *t5Path, *vaePath} {
		if _, err := os.Stat(p); err != nil {
			log.Fatal(err)
		}
	}
	if *quality < 1 || *quality > 100 {
		log.Fatalf("bad -quality %d: want 1 to 100", *quality)
	}
	if *prompt == "" {
		log.Fatal("-prompt is required")
	}
	if *t5Prompt == "" {
		*t5Prompt = *prompt
	}
	width, height, err := parseSize(*size)
	if err != nil {
		log.Fatal(err)
	}
	if *seed == 0 {
		*seed = rand.Uint64()
	}
	if *shift == 0 {
		*shift = flux.Shift(width, height, flux.DefaultMaxShift, flux.DefaultBaseShift)
	}

	var loras []*flux.LoRA
	for _, arg := range loraArgs {
		path, strength := parseLoRA(arg)
		if _, err := os.Stat(path); err != nil && filepath.Base(path) == path {
			path = filepath.Join(modelsDir, "loras", path)
		}
		l, err := flux.LoadLoRA(path, strength, flux.Dev)
		if err != nil {
			log.Fatal(err)
		}
		log.Printf("using LoRA %s at strength %g", path, strength)
		loras = append(loras, l)
	}

	err = generate(config{
		loras: loras,
		model: *model, clip: *clipPath, t5: *t5Path, vae: *vaePath,
		prompt: *prompt, t5Prompt: *t5Prompt,
		width: width, height: height, steps: *steps, guidance: float32(*guidance),
		seed: *seed, shift: *shift, out: *out, quality: *quality, fp32: *fp32,
	})
	if err != nil {
		log.Fatal(err)
	}
}

type config struct {
	model, clip, t5, vae string
	prompt, t5Prompt     string
	width, height, steps int
	quality              int
	guidance             float32
	seed                 uint64
	shift                float64
	out                  string
	fp32                 bool
	loras                []*flux.LoRA
}

// parseLoRA splits a -lora argument, FILE or FILE:STRENGTH.
func parseLoRA(s string) (path string, strength float32) {
	if i := strings.LastIndexByte(s, ':'); i >= 0 {
		if v, err := strconv.ParseFloat(s[i+1:], 32); err == nil {
			return s[:i], float32(v)
		}
	}
	return s, 1
}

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

func generate(c config) error {
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		return err
	}
	defer acc.Close()
	start := time.Now()

	// Text conditioning, then free the encoders: T5-XXL and the DiT don't
	// fit together.
	cond, err := encode(c, acc)
	if err != nil {
		return err
	}
	log.Printf("encoded in %v: %d T5 tokens", time.Since(start).Round(time.Millisecond), cond.Txt.Shape[0])

	// Sampling, in bf16 as ComfyUI does. The other models are fast enough in
	// fp32.
	precision := "fp32"
	if !c.fp32 && acc.SetBF16(true) {
		precision = "bf16"
	}
	dit, err := flux.LoadDiT(acc, c.model, flux.Dev)
	if err != nil {
		return err
	}
	if err := dit.SetLoRAs(c.loras...); err != nil {
		return err
	}
	down := flux.FluxVAE.Downscale()
	noise := array.MakeAF32(flux.FluxVAE.LatentChannels, c.height/down, c.width/down)
	r := rand.New(rand.NewPCG(c.seed, 0))
	for i := range noise.V {
		noise.V[i] = float32(r.NormFloat64())
	}
	sigmas := flux.Sigmas(c.shift, c.steps)
	log.Printf("sampling %dx%d in %s, %d steps, seed %d, shift %.4f, guidance %g", c.width, c.height, precision, c.steps, c.seed, c.shift, c.guidance)
	stepStart := time.Now()
	latent, err := flux.SampleEuler(dit.Velocity(cond.Txt, cond.Vec, cond.Guidance), noise, sigmas, flux.FluxVAE,
		func(i int, _ *array.AF32) {
			if i > 0 {
				log.Printf("step %d/%d took %v", i, c.steps, time.Since(stepStart).Round(time.Millisecond))
			}
			stepStart = time.Now()
		})
	dit.Close()
	acc.SetBF16(false)
	if err != nil {
		return err
	}
	log.Printf("step %d/%d took %v", c.steps, c.steps, time.Since(stepStart).Round(time.Millisecond))

	// Decoding.
	vae, err := flux.LoadVAE(acc, c.vae, flux.FluxVAE)
	if err != nil {
		return err
	}
	img, err := vae.Decode(latent)
	vae.Close()
	if err != nil {
		return err
	}
	if err := writeImage(c.out, img, c.quality); err != nil {
		return err
	}
	log.Printf("wrote %s in %v", c.out, time.Since(start).Round(time.Second))
	return nil
}

// encode computes the conditioning on the GPU. T5-XXL needs about 10 GB of
// it. (The CPU backend is single-threaded, and takes over 10 minutes.)
func encode(c config, acc toolbox.Accelerator) (*flux.Conditioning, error) {
	log.Printf("encoding the prompt")
	enc, err := flux.LoadTextEncoders(acc, c.clip, c.t5, c.loras...)
	if err != nil {
		return nil, fmt.Errorf("loading the text encoders (T5-XXL needs about 10 GB of free GPU memory): %w", err)
	}
	defer enc.Close()
	return enc.Encode(c.prompt, c.t5Prompt, c.guidance)
}

// writeImage writes an image (H, W, 3) with values in [0, 1] as a PNG if
// path ends in .png, and otherwise as a JPEG of the given quality. It
// converts to 8 bits as ComfyUI's SaveImage does (truncating 255x).
func writeImage(path string, a *array.AF32, quality int) error {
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
