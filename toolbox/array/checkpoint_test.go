//go:build unix

package array

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func writeTensors(t *testing.T, path string, tensors map[string]*AF32) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := WriteSafeTensors(f, tensors); err != nil {
		t.Fatal(err)
	}
}

func TestMapCheckpoint(t *testing.T) {
	a := &AF32{Shape: []int{2}, V: []float32{1, 2}}
	b := &AF32{Shape: []int{3}, V: []float32{3, 4, 5}}

	sharded := t.TempDir()
	writeTensors(t, filepath.Join(sharded, "model-00001-of-00002.safetensors"), map[string]*AF32{"a": a})
	writeTensors(t, filepath.Join(sharded, "model-00002-of-00002.safetensors"), map[string]*AF32{"b": b})
	index := `{"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}`
	if err := os.WriteFile(filepath.Join(sharded, "model.safetensors.index.json"), []byte(index), 0o644); err != nil {
		t.Fatal(err)
	}
	single := t.TempDir()
	writeTensors(t, filepath.Join(single, "model.safetensors"), map[string]*AF32{"a": a, "b": b})

	for _, path := range []string{sharded, single, filepath.Join(single, "model.safetensors")} {
		c, err := MapCheckpoint(path)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		for name, want := range map[string]*AF32{"a": a, "b": b} {
			got, err := c.ReadAF32(name)
			if err != nil {
				t.Fatalf("%s: %v", path, err)
			}
			if !slices.Equal(got.V, want.V) {
				t.Errorf("%s: %s is %v, want %v", path, name, got.V, want.V)
			}
		}
		if _, err := c.ReadAF32("c"); err == nil {
			t.Errorf("%s: no error reading a missing tensor", path)
		}
		if err := c.Close(); err != nil {
			t.Error(err)
		}
	}
}

func TestCheckpointAlias(t *testing.T) {
	// A diffusers-style name, with no index.
	dir := t.TempDir()
	a := &AF32{Shape: []int{3, 2}, V: []float32{1, 2, 3, 4, 5, 6}}
	writeTensors(t, filepath.Join(dir, "diffusion_pytorch_model.safetensors"), map[string]*AF32{"a": a})
	c, err := MapCheckpoint(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if err := c.Alias("b", "a"); err != nil {
		t.Fatal(err)
	}
	got, err := c.ReadAF32("b")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.V, a.V) || !slices.Equal(got.Shape, a.Shape) || !slices.Equal(c.Tensors["b"].Shape, a.Shape) {
		t.Errorf("b is %v%v, want %v%v", got.V, got.Shape, a.V, a.Shape)
	}
	if err := c.Alias("b", "a"); err == nil {
		t.Error("Alias of an existing name succeeded")
	}
	if err := c.Alias("c", "missing"); err == nil {
		t.Error("Alias of a missing tensor succeeded")
	}
}
