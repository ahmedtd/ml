// Command flux-generate generates an image from a text prompt with Flux-dev,
// on the GPU, as ComfyUI's default Flux-dev workflow does: CLIPTextEncodeFlux
// with FluxGuidance, ModelSamplingFlux, KSampler (euler, simple, cfg 1), and
// VAEDecode.
//
//	go run ./cmd/flux-generate -prompt "a red fox in the snow" -o fox.png
//
// The models are read from ComfyUI's models directory (-models, default
// $ML_FLUX_DIR): text_encoders/clip_l.safetensors,
// text_encoders/t5xxl_fp16.safetensors, diffusion_models/flux1-dev.safetensors
// and vae/ae.safetensors. They don't all fit in GPU memory at once, so each
// stage loads its model and frees it before the next.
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
		models   = flag.String("models", os.Getenv("ML_FLUX_DIR"), "ComfyUI's models directory")
		prompt   = flag.String("prompt", "", "the prompt, in ComfyUI's syntax (\"(text:1.2)\" weights text)")
		t5Prompt = flag.String("t5-prompt", "", "a different prompt for T5-XXL (default: -prompt)")
		size     = flag.String("size", "1024x1024", "image size, WIDTHxHEIGHT, multiples of 16")
		steps    = flag.Int("steps", 20, "sampling steps")
		guidance = flag.Float64("guidance", 3.5, "distilled guidance (FluxGuidance)")
		seed     = flag.Uint64("seed", 0, "noise seed (0: random)")
		shift    = flag.Float64("shift", 0, "schedule shift (default: ModelSamplingFlux's, from the size)")
		out      = flag.String("o", "flux.png", "output PNG")
	)
	flag.Parse()
	if *models == "" {
		log.Fatal("set -models or $ML_FLUX_DIR to ComfyUI's models directory")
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

	err = generate(config{
		models: *models, prompt: *prompt, t5Prompt: *t5Prompt,
		width: width, height: height, steps: *steps, guidance: float32(*guidance),
		seed: *seed, shift: *shift, out: *out,
	})
	if err != nil {
		log.Fatal(err)
	}
}

type config struct {
	models, prompt, t5Prompt string
	width, height, steps     int
	guidance                 float32
	seed                     uint64
	shift                    float64
	out                      string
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

	// Sampling.
	dit, err := flux.LoadDiT(acc, filepath.Join(c.models, "diffusion_models", "flux1-dev.safetensors"), flux.Dev)
	if err != nil {
		return err
	}
	down := flux.FluxVAE.Downscale()
	noise := array.MakeAF32(flux.FluxVAE.LatentChannels, c.height/down, c.width/down)
	r := rand.New(rand.NewPCG(c.seed, 0))
	for i := range noise.V {
		noise.V[i] = float32(r.NormFloat64())
	}
	sigmas := flux.Sigmas(c.shift, c.steps)
	log.Printf("sampling %dx%d, %d steps, seed %d, shift %.4f, guidance %g", c.width, c.height, c.steps, c.seed, c.shift, c.guidance)
	stepStart := time.Now()
	latent, err := flux.SampleEuler(dit.Velocity(cond.Txt, cond.Vec, cond.Guidance), noise, sigmas, flux.FluxVAE,
		func(i int, _ *array.AF32) {
			if i > 0 {
				log.Printf("step %d/%d took %v", i, c.steps, time.Since(stepStart).Round(time.Millisecond))
			}
			stepStart = time.Now()
		})
	dit.Close()
	if err != nil {
		return err
	}
	log.Printf("step %d/%d took %v", c.steps, c.steps, time.Since(stepStart).Round(time.Millisecond))

	// Decoding.
	vae, err := flux.LoadVAE(acc, filepath.Join(c.models, "vae", "ae.safetensors"), flux.FluxVAE)
	if err != nil {
		return err
	}
	img, err := vae.Decode(latent)
	vae.Close()
	if err != nil {
		return err
	}
	if err := writePNG(c.out, img); err != nil {
		return err
	}
	log.Printf("wrote %s in %v", c.out, time.Since(start).Round(time.Second))
	return nil
}

// encode computes the conditioning on the GPU. T5-XXL needs about 10 GB of
// it. (The CPU backend is single-threaded, and takes over 10 minutes.)
func encode(c config, acc toolbox.Accelerator) (*flux.Conditioning, error) {
	log.Printf("encoding the prompt")
	enc, err := flux.LoadTextEncoders(acc,
		filepath.Join(c.models, "text_encoders", "clip_l.safetensors"),
		filepath.Join(c.models, "text_encoders", "t5xxl_fp16.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("loading the text encoders (T5-XXL needs about 10 GB of free GPU memory): %w", err)
	}
	defer enc.Close()
	return enc.Encode(c.prompt, c.t5Prompt, c.guidance)
}

// writePNG writes an image (H, W, 3) with values in [0, 1], converting to 8
// bits as ComfyUI's SaveImage does (truncating 255x).
func writePNG(path string, a *array.AF32) error {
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
	return errors.Join(png.Encode(f, img), f.Close())
}
