package mossimage

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// VAE decodes MOSS-Image's latents, (128, h, w), with FLUX.2's VAE. Each
// latent pixel is a 2x2 patch of the VAE's 32-channel latent, normalized by
// the VAE's batch norm statistics.
type VAE struct {
	vae       *flux.VAE
	cfg       flux.VAEConfig
	mean, std []float32 // by channel of the patched latent
}

// batchNormEps is the epsilon of the VAE's batch norm (its config's
// batch_norm_eps).
const batchNormEps = 1e-4

// LoadVAE reads the VAE's decoder: path is the release's vae directory, or a
// file with its tensor names. cfg is flux.Flux2VAE but in tests.
func LoadVAE(acc toolbox.Accelerator, path string, cfg flux.VAEConfig) (*VAE, error) {
	f, err := array.MapCheckpoint(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	v := &VAE{cfg: cfg}
	mean, err := f.ReadAF32("bn.running_mean")
	if err != nil {
		return nil, fmt.Errorf("%s: %w (it should be FLUX.2's VAE)", path, err)
	}
	variance, err := f.ReadAF32("bn.running_var")
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if n := 4 * cfg.LatentChannels; len(mean.V) != n || len(variance.V) != n {
		return nil, fmt.Errorf("%s: batch norm statistics of %d and %d channels, want %d", path, len(mean.V), len(variance.V), n)
	}
	v.mean = mean.V
	for _, x := range variance.V {
		v.std = append(v.std, float32(math.Sqrt(float64(x+batchNormEps))))
	}
	if v.vae, err = flux.LoadVAE(acc, path, cfg); err != nil {
		return nil, err
	}
	return v, nil
}

// Close frees the accelerator memory.
func (v *VAE) Close() { v.vae.Close() }

// Decode decodes a latent (4*LatentChannels, h, w) from the sampler to an
// image (16h, 16w, 3) with values in [0, 1].
func (v *VAE) Decode(latent *array.AF32) (*array.AF32, error) {
	c := v.cfg.LatentChannels
	if len(latent.Shape) != 3 || latent.Shape[0] != 4*c {
		return nil, fmt.Errorf("latent has shape %v, want (%d, h, w)", latent.Shape, 4*c)
	}
	h, w := latent.Shape[1], latent.Shape[2]
	// Channel ch*4 + dy*2 + dx of pixel (y, x) is channel ch of pixel
	// (2y+dy, 2x+dx).
	z := array.MakeAF32(c, 2*h, 2*w)
	for ch := range c {
		for d := range 4 {
			i := ch*4 + d
			dy, dx := d/2, d%2
			for y := range h {
				for x := range w {
					z.V[(ch*2*h+2*y+dy)*2*w+2*x+dx] = latent.V[(i*h+y)*w+x]*v.std[i] + v.mean[i]
				}
			}
		}
	}
	return v.vae.Decode(z)
}
