package flux

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

// TestDiffusersVAEMatchesBFL checks that the VAE of Tongyi-MAI/Z-Image-Turbo,
// in diffusers' layout, loads as the same decoder as BFL's ae.safetensors,
// whose weights it has rounded to BF16.
func TestDiffusersVAEMatchesBFL(t *testing.T) {
	dir := fluxDir(t)
	release, err := hfhub.Snapshot("Tongyi-MAI/Z-Image-Turbo")
	if err != nil {
		t.Skip(err)
	}
	if _, err := os.Stat(filepath.Join(release, "vae")); err != nil {
		t.Skip(err)
	}
	acc := simdops.Accelerator{}
	bfl, err := LoadVAE(acc, filepath.Join(dir, "vae", "ae.safetensors"), FluxVAE)
	if err != nil {
		t.Fatal(err)
	}
	defer bfl.Close()
	diffusers, err := LoadVAE(acc, filepath.Join(release, "vae"), FluxVAE)
	if err != nil {
		t.Fatal(err)
	}
	defer diffusers.Close()

	if len(bfl.weights) != len(diffusers.weights) {
		t.Errorf("%d tensors, want %d", len(diffusers.weights), len(bfl.weights))
	}
	for name, want := range bfl.weights {
		got, ok := diffusers.weights[name]
		if !ok {
			t.Errorf("no %s", name)
			continue
		}
		// The attention's 1x1 convolutions are matrices in diffusers'.
		bits := make([]uint16, len(want.Init.V))
		array.F32ToBF16(bits, want.Init.V)
		rounded := make([]float32, len(bits))
		array.BF16ToF32(rounded, bits)
		if !slices.Equal(got.Init.V, rounded) {
			t.Errorf("%s differs: %v, want %v", name, got.Shape, want.Shape)
		}
	}
}
