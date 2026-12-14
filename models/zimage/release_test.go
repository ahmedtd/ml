package zimage

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/internal/stream"
	"github.com/ahmedtd/ml/toolbox/array"
)

// TestReleaseMatchesComfyUI checks that the diffusion model of
// Tongyi-MAI/Z-Image-Turbo, in diffusers' layout, has the same weights as
// ComfyUI's z_image_turbo_bf16.safetensors, under the names that the model
// reads them by (see DiT.alias).
func TestReleaseMatchesComfyUI(t *testing.T) {
	dir := os.Getenv("ML_FLUX_DIR")
	if dir == "" {
		t.Skip("ML_FLUX_DIR not set")
	}
	release, err := hfhub.Snapshot("Tongyi-MAI/Z-Image-Turbo")
	if err != nil {
		t.Skip(err)
	}
	open := func(path string) *DiT {
		t.Helper()
		if _, err := os.Stat(path); err != nil {
			t.Skip(err)
		}
		w, err := stream.Open(nil, path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(w.Close)
		d := &DiT{Config: Turbo, weights: w}
		if !w.FindPrefix("cap_embedder.1.weight") {
			t.Fatalf("%s: no cap_embedder.1.weight", path)
		}
		if err := d.alias(); err != nil {
			t.Fatal(err)
		}
		return d
	}
	comfy := open(filepath.Join(dir, "diffusion_models", "z_image_turbo_bf16.safetensors"))
	diffusers := open(filepath.Join(release, "transformer"))

	n := 0
	for _, name := range comfy.weights.Names() {
		want, err := comfy.weights.ReadAF32(name)
		if err != nil {
			t.Fatal(err)
		}
		got, err := diffusers.weights.ReadAF32(name)
		if block, ok := strings.CutSuffix(name, ".attention.qkv.weight"); ok {
			got, err = readQKV(diffusers, block)
		}
		if err != nil {
			t.Error(err)
			continue
		}
		if !slices.Equal(got.Shape, want.Shape) || !slices.Equal(got.V, want.V) {
			t.Errorf("%s differs: %v, want %v", name, got.Shape, want.Shape)
		}
		n++
	}
	t.Logf("%d tensors match", n)
}

// readQKV reads a block's to_q, to_k and to_v, as one matrix.
func readQKV(d *DiT, block string) (*array.AF32, error) {
	out := &array.AF32{}
	for _, p := range []string{"to_q", "to_k", "to_v"} {
		a, err := d.weights.ReadAF32(block + ".attention." + p + ".weight")
		if err != nil {
			return nil, err
		}
		out.V = append(out.V, a.V...)
		if out.Shape == nil {
			out.Shape = slices.Clone(a.Shape)
		} else {
			out.Shape[0] += a.Shape[0]
		}
	}
	return out, nil
}
