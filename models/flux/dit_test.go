package flux

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// fluxDir returns $ML_FLUX_DIR (ComfyUI's models directory), or skips the
// test.
func fluxDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("ML_FLUX_DIR")
	if dir == "" {
		t.Skip("ML_FLUX_DIR not set")
	}
	return dir
}

func gpu(t *testing.T) *wgpuops.Accelerator {
	t.Helper()
	acc, err := wgpuops.NewAccelerator(nil)
	if errors.Is(err, wgpuops.ErrNoAdapter) {
		t.Skip(err)
	} else if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(acc.Close)
	return acc
}

// batched adds a leading batch dimension of 1, as the golden tensors have.
func batched(a *array.AF32) *array.AF32 {
	return &array.AF32{V: a.V, Shape: append([]int{1}, a.Shape...)}
}

func TestPackMatchesComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_dit.safetensors", "dit (python/gen_flux_golden.py)")
	x, err := ref.ReadAF32("x")
	if err != nil {
		t.Fatal(err)
	}
	latent := &array.AF32{V: x.V, Shape: x.Shape[1:]}
	packed, err := Pack(latent, 2)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "img_packed", batched(packed), 0, 0)
	back, err := Unpack(packed, 16, 16, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(back.V, latent.V) {
		t.Error("Unpack(Pack(x)) != x")
	}
}

func TestRopeTablesMatchComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_dit.safetensors", "dit (python/gen_flux_golden.py)")
	cos, sin := ropeTables(Dev, 256, 16, 16)
	golden.CompareArray(t, ref, "pe_cos", cos, 1e-6, 0)
	golden.CompareArray(t, ref, "pe_sin", sin, 1e-6, 0)
}

// TestDiTMatchesComfyUI runs Flux-dev on the GPU on a 256x256 image's
// latent, and compares the activations with ComfyUI's, run in fp32 by
// python/gen_flux_golden.py dit.
func TestDiTMatchesComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_dit.safetensors", "dit (python/gen_flux_golden.py)")
	dir := fluxDir(t)
	acc := gpu(t)

	start := time.Now()
	d, err := LoadDiT(acc, filepath.Join(dir, "diffusion_models", "flux1-dev.safetensors"), Dev)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()

	read := func(name string) *array.AF32 {
		a, err := ref.ReadAF32(name)
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	x, context, y := read("x"), read("context"), read("y")
	img, err := Pack(&array.AF32{V: x.V, Shape: x.Shape[1:]}, 2)
	if err != nil {
		t.Fatal(err)
	}
	txt := &array.AF32{V: context.V, Shape: context.Shape[1:]}
	vec := &array.AF32{V: y.V, Shape: y.Shape[1:]}
	timestep, guidance := read("timestep").V[0], read("guidance").V[0]

	// Relative tolerances (against each tensor's largest value): float32
	// rounding grows through the blocks, as it does in T5 (see its test).
	tolerance := map[string]float64{
		"img_in": 1e-5, "txt_in": 1e-5, "vec": 1e-5,
		"double.0.img": 1e-4, "double.0.txt": 1e-4,
		"double.1.img": 1e-4, "double.1.txt": 1e-4,
		"double.18.img": 1e-3, "double.18.txt": 1e-3,
		"single.0": 1e-3, "single.1": 1e-3, "single.37": 1e-3,
		"final": 1e-3,
	}
	d.Trace = func(name string, v *autograd.Value) error {
		rtol, ok := tolerance[name]
		if !ok {
			return nil
		}
		got := &array.AF32{V: make([]float32, tensor.Size(v.Shape)), Shape: v.Shape}
		if err := v.Get(got); err != nil {
			return err
		}
		if name != "vec" { // vec is (1, width) already
			got = batched(got)
		}
		golden.CompareArray(t, ref, name, got, 0, rtol)
		return nil
	}
	out, err := d.Forward(img, 16, 16, txt, vec, timestep, guidance)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("forward pass took %v (including the first upload)", time.Since(start))

	latent, err := Unpack(out, 16, 16, 2)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "out", batched(latent), 0, 1e-3)

	// A second pass reuses everything, so it's the steady-state time.
	start = time.Now()
	d.Trace = nil
	if _, err := d.Forward(img, 16, 16, txt, vec, timestep, guidance); err != nil {
		t.Fatal(err)
	}
	t.Logf("second forward pass took %v", time.Since(start))
}
