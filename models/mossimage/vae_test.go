package mossimage

import (
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/golden"
	"github.com/ahmedtd/ml/toolbox/vkops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// tinyVAEPath has a FLUX.2 VAE with random weights, and the pipeline's
// decoding of a latent.
const tinyVAEPath = "testdata/tiny_vae.safetensors"

var tinyVAE = flux.VAEConfig{LatentChannels: 4, Channels: 8, ChannelMult: []int{1, 2}, ResBlocks: 1, Groups: 4, Scale: 1}

// checkDecode decodes ref's latent and compares the image with ref's
// decoding, which is before the mapping to [0, 1].
func checkDecode(t *testing.T, acc toolbox.Accelerator, path string, cfg flux.VAEConfig, ref *array.SafeTensorsFile, atol float64) {
	t.Helper()
	v, err := LoadVAE(acc, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	img, err := v.Decode(read(t, ref, "latent"))
	if err != nil {
		t.Fatal(err)
	}
	want := golden.Read(t, ref, "decoded")
	if !slices.Equal(img.Shape, want.Shape) {
		t.Fatalf("image is %v, want %v", img.Shape, want.Shape)
	}
	var maxErr float64
	for k, x := range want.V {
		maxErr = max(maxErr, math.Abs(float64(img.V[want.Flat(k)]-min(max((x+1)/2, 0), 1))))
	}
	t.Logf("max |err| %.2e", maxErr)
	if maxErr > atol {
		t.Errorf("max |err| %g, want at most %g", maxErr, atol)
	}
}

func TestTinyVAEMatchesPipeline(t *testing.T) {
	ref := golden.Open(t, tinyVAEPath)
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) { checkDecode(t, acc, tinyVAEPath, tinyVAE, ref, 1e-5) })
	}
}

// TestVAEMatchesPipeline checks the release's VAE against the pipeline's
// decoding in fp32.
func TestVAEMatchesPipeline(t *testing.T) {
	dir := filepath.Join(releaseDir(t), "vae")
	ref := goldendata.Open(t, "mossimage_vae.safetensors")
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	defer acc.Close()
	checkDecode(t, acc, dir, flux.Flux2VAE, ref, 1e-5)
}

// checkEncode encodes ref's image and compares the latent with ref's.
func checkEncode(t *testing.T, acc toolbox.Accelerator, path string, cfg flux.VAEConfig, ref *array.SafeTensorsFile, atol float64) {
	t.Helper()
	v, err := LoadVAEEncoder(acc, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	latent, err := v.Encode(read(t, ref, "image"))
	if err != nil {
		t.Fatal(err)
	}
	want := golden.Read(t, ref, "latent")
	if !slices.Equal(latent.Shape, want.Shape) {
		t.Fatalf("latent is %v, want %v", latent.Shape, want.Shape)
	}
	maxErr, maxAbs := want.Errors(latent.V)
	t.Logf("max |err| %.2e, of max |value| %.2g", maxErr, maxAbs)
	if !(maxErr <= atol) {
		t.Errorf("max |err| %g, want at most %g", maxErr, atol)
	}
}

// TestTinyVAEEncoderMatchesDiffusers checks the encoder against diffusers'
// AutoencoderKLFlux2 with random weights, normalized as FLUX.2's pipelines
// normalize their latents.
func TestTinyVAEEncoderMatchesDiffusers(t *testing.T) {
	const path = "testdata/tiny_vae_encoder.safetensors"
	ref := golden.Open(t, path)
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) { checkEncode(t, acc, path, tinyVAE, ref, 2e-5) })
	}
}

// TestVAEEncoderMatchesDiffusers is TestTinyVAEEncoderMatchesDiffusers for the
// release's VAE, in fp32.
func TestVAEEncoderMatchesDiffusers(t *testing.T) {
	dir := filepath.Join(releaseDir(t), "vae")
	ref := goldendata.Open(t, "mossimage_vae_encoder.safetensors")
	acc, err := vkops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	defer acc.Close()
	checkEncode(t, acc, dir, flux.Flux2VAE, ref, 5e-5)
}

// TestVAERoundTrip1024 checks that encoding a 1024x1024 image fits in the
// accelerator's limits, and that decoding the latent gives the image back.
func TestVAERoundTrip1024(t *testing.T) {
	if testing.Short() {
		t.Skip("slow")
	}
	dir := filepath.Join(releaseDir(t), "vae")
	acc, err := vkops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	defer acc.Close()
	const size = 1024
	img := array.MakeAF32(size, size, 3)
	for y := range size {
		for x := range size {
			fx, fy := float64(x)/size, float64(y)/size
			copy(img.V[(y*size+x)*3:], []float32{float32(fx), float32(fy), float32(0.5 + 0.5*math.Sin(12*fx+7*fy))})
		}
	}
	enc, err := LoadVAEEncoder(acc, dir, flux.Flux2VAE)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	latent, err := enc.Encode(img)
	enc.Close()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("encode took %v", time.Since(start))
	dec, err := LoadVAE(acc, dir, flux.Flux2VAE)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	got, err := dec.Decode(latent)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for i, w := range img.V {
		d := float64(got.V[i] - w)
		sum += d * d
	}
	psnr := -10 * math.Log10(sum/float64(len(img.V)))
	t.Logf("PSNR %.1f dB", psnr)
	if !(psnr > 30) {
		t.Errorf("PSNR is %.1f dB, want more than 30", psnr)
	}
}
