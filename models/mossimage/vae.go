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
	vae *flux.VAE
	latentNorm
}

// VAEEncoder encodes images to MOSS-Image's latents: the reverse of VAE.
type VAEEncoder struct {
	enc *flux.VAEEncoder
	latentNorm
}

// latentNorm converts between the VAE's latents and MOSS-Image's.
type latentNorm struct {
	channels  int       // of the VAE's latent
	mean, std []float32 // by channel of the patched latent
}

// batchNormEps is the epsilon of the VAE's batch norm (its config's
// batch_norm_eps).
const batchNormEps = 1e-4

// LoadVAE reads the VAE's decoder: path is the release's vae directory, or a
// file with its tensor names. cfg is flux.Flux2VAE but in tests.
func LoadVAE(acc toolbox.Accelerator, path string, cfg flux.VAEConfig) (*VAE, error) {
	norm, err := loadLatentNorm(path, cfg)
	if err != nil {
		return nil, err
	}
	vae, err := flux.LoadVAE(acc, path, cfg)
	if err != nil {
		return nil, err
	}
	return &VAE{vae, norm}, nil
}

// LoadVAEEncoder is LoadVAE for the VAE's encoder.
func LoadVAEEncoder(acc toolbox.Accelerator, path string, cfg flux.VAEConfig) (*VAEEncoder, error) {
	norm, err := loadLatentNorm(path, cfg)
	if err != nil {
		return nil, err
	}
	enc, err := flux.LoadVAEEncoder(acc, path, cfg)
	if err != nil {
		return nil, err
	}
	return &VAEEncoder{enc, norm}, nil
}

func loadLatentNorm(path string, cfg flux.VAEConfig) (latentNorm, error) {
	v := latentNorm{channels: cfg.LatentChannels}
	f, err := array.MapCheckpoint(path)
	if err != nil {
		return v, err
	}
	defer f.Close()
	mean, err := f.ReadAF32("bn.running_mean")
	if err != nil {
		return v, fmt.Errorf("%s: %w (it should be FLUX.2's VAE)", path, err)
	}
	variance, err := f.ReadAF32("bn.running_var")
	if err != nil {
		return v, fmt.Errorf("%s: %w", path, err)
	}
	if n := 4 * cfg.LatentChannels; len(mean.V) != n || len(variance.V) != n {
		return v, fmt.Errorf("%s: batch norm statistics of %d and %d channels, want %d", path, len(mean.V), len(variance.V), n)
	}
	v.mean = mean.V
	for _, x := range variance.V {
		v.std = append(v.std, float32(math.Sqrt(float64(x+batchNormEps))))
	}
	return v, nil
}

// Close frees the accelerator memory.
func (v *VAE) Close() { v.vae.Close() }

// Close frees the accelerator memory.
func (v *VAEEncoder) Close() { v.enc.Close() }

// Encode encodes an image (H, W, 3) with values in [0, 1], as Decode returns,
// to a latent (4*LatentChannels, h, w) as Decode takes and the DiT is trained
// on. H and W must be multiples of 16. It's the mean of the encoder's
// distribution, as FLUX.2's pipelines encode images.
func (v *VAEEncoder) Encode(img *array.AF32) (*array.AF32, error) {
	size := 2 * v.enc.Config.Downscale()
	if len(img.Shape) != 3 || img.Shape[0]%size != 0 || img.Shape[1]%size != 0 {
		return nil, fmt.Errorf("image has shape %v, want (H, W, 3) with H and W multiples of %d", img.Shape, size)
	}
	z, err := v.enc.Encode(img)
	if err != nil {
		return nil, err
	}
	h, w := z.Shape[1]/2, z.Shape[2]/2
	latent := array.MakeAF32(4*v.channels, h, w)
	v.eachPatched(h, w, func(patched, plain, i int) {
		latent.V[patched] = (z.V[plain] - v.mean[i]) / v.std[i]
	})
	return latent, nil
}

// eachPatched calls f for every element of a latent (4*channels, h, w), with
// its index, the index of the same element in the VAE's latent (channels, 2h,
// 2w), and its channel. Channel ch*4 + dy*2 + dx of pixel (y, x) is channel ch
// of pixel (2y+dy, 2x+dx).
func (v *latentNorm) eachPatched(h, w int, f func(patched, plain, i int)) {
	for i := range 4 * v.channels {
		ch, dy, dx := i/4, i%4/2, i%2
		for y := range h {
			for x := range w {
				f((i*h+y)*w+x, (ch*2*h+2*y+dy)*2*w+2*x+dx, i)
			}
		}
	}
}

// Decode decodes a latent (4*LatentChannels, h, w) from the sampler to an
// image (16h, 16w, 3) with values in [0, 1].
func (v *VAE) Decode(latent *array.AF32) (*array.AF32, error) {
	c := v.channels
	if len(latent.Shape) != 3 || latent.Shape[0] != 4*c {
		return nil, fmt.Errorf("latent has shape %v, want (%d, h, w)", latent.Shape, 4*c)
	}
	h, w := latent.Shape[1], latent.Shape[2]
	z := array.MakeAF32(c, 2*h, 2*w)
	v.eachPatched(h, w, func(patched, plain, i int) {
		z.V[plain] = latent.V[patched]*v.std[i] + v.mean[i]
	})
	return v.vae.Decode(z)
}
