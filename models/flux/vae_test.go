package flux

import (
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// nchw reorders an image batch (N, H, W, C) to (N, C, H, W), as PyTorch has
// it.
func nchw(a *array.AF32) *array.AF32 {
	n, h, w, c := a.Shape[0], a.Shape[1], a.Shape[2], a.Shape[3]
	out := array.MakeAF32(n, c, h, w)
	for b := range n {
		for p := range h * w {
			for ch := range c {
				out.V[(b*c+ch)*h*w+p] = a.V[(b*h*w+p)*c+ch]
			}
		}
	}
	return out
}

// TestVAEMatchesComfyUI decodes a random 64x64 latent (a 512x512 image) on
// the GPU, and compares with ComfyUI's decoder, run in fp32 by
// python/gen_flux_golden.py vae.
func TestVAEMatchesComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_vae.safetensors", "vae (python/gen_flux_golden.py)")
	dir := fluxDir(t)
	acc := gpu(t)

	v, err := LoadVAE(acc, filepath.Join(dir, "vae", "ae.safetensors"), FluxVAE)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	latent, err := ref.ReadAF32("latent")
	if err != nil {
		t.Fatal(err)
	}
	latent.Shape = latent.Shape[1:]

	v.Trace = func(name string, x *autograd.Value) error {
		got := array.MakeAF32(x.Shape...)
		if err := x.Get(got); err != nil {
			return err
		}
		golden.CompareArray(t, ref, name, nchw(got), 0, 1e-4)
		return nil
	}
	start := time.Now()
	img, err := v.Decode(latent)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("decode took %v (including the first upload)", time.Since(start))
	img.Shape = append([]int{1}, img.Shape...)
	golden.CompareArray(t, ref, "image", nchw(img), 1e-4, 0)

	v.Trace = nil
	start = time.Now()
	if _, err := v.Decode(latent); err != nil {
		t.Fatal(err)
	}
	t.Logf("second decode took %v", time.Since(start))
}

// TestVAEDecodes1024 checks that a 1024x1024 image, the usual Flux size,
// decodes within the accelerator's memory and buffer limits.
func TestVAEDecodes1024(t *testing.T) {
	if testing.Short() {
		t.Skip("slow")
	}
	dir := fluxDir(t)
	acc := gpu(t)
	v, err := LoadVAE(acc, filepath.Join(dir, "vae", "ae.safetensors"), FluxVAE)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	latent := array.MakeAF32(16, 128, 128)
	for i := range latent.V {
		latent.V[i] = float32(i%7) - 3
	}
	start := time.Now()
	img, err := v.Decode(latent)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("decode took %v", time.Since(start))
	if want := []int{1024, 1024, 3}; !slices.Equal(img.Shape, want) {
		t.Fatalf("image has shape %v, want %v", img.Shape, want)
	}
	for i, x := range img.V {
		if !(x >= 0 && x <= 1) {
			t.Fatalf("pixel value %d is %v", i, x)
		}
	}
}
