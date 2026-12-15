package mossimage

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// tinyVAEPath has a FLUX.2 VAE with random weights, and the pipeline's
// decoding of a latent. It's written by python/gen_mossimage_golden.py tiny.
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
	want := read(t, ref, "decoded")
	if !slices.Equal(img.Shape, want.Shape) {
		t.Fatalf("image is %v, want %v", img.Shape, want.Shape)
	}
	var maxErr float64
	for i, x := range want.V {
		maxErr = max(maxErr, math.Abs(float64(img.V[i]-min(max((x+1)/2, 0), 1))))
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
// decoding in fp32, from python/gen_mossimage_golden.py vae.
func TestVAEMatchesPipeline(t *testing.T) {
	dir := filepath.Join(releaseDir(t), "vae")
	ref := golden.OpenGolden(t, "mossimage_vae.safetensors", "vae (python/gen_mossimage_golden.py)")
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	defer acc.Close()
	checkDecode(t, acc, dir, flux.Flux2VAE, ref, 1e-5)
}
