// Package imagegen has what the image generation commands share.
package imagegen

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox/array"
)

// ParseSize parses an image size, WIDTHxHEIGHT. Both must be multiples of 16:
// the VAE's 8, times the 2 x 2 patches of the diffusion models.
func ParseSize(s string) (w, h int, err error) {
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

// Noise returns seeded Gaussian noise in the shape of the Flux VAE's latent for
// an image of the given size.
func Noise(seed uint64, width, height int) *array.AF32 {
	down := flux.FluxVAE.Downscale()
	noise := array.MakeAF32(flux.FluxVAE.LatentChannels, height/down, width/down)
	r := rand.New(rand.NewPCG(seed, 0))
	for i := range noise.V {
		noise.V[i] = float32(r.NormFloat64())
	}
	return noise
}

// Write writes an image (H, W, 3) with values in [0, 1] as a PNG if
// path ends in .png, and otherwise as a JPEG of the given quality. It
// converts to 8 bits as ComfyUI's SaveImage does (truncating 255x).
func Write(path string, a *array.AF32, quality int) error {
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
