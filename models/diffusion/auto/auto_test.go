package auto

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
)

// writeCheckpoint writes a .safetensors file with a tiny tensor of each name.
func writeCheckpoint(t *testing.T, names ...string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.safetensors")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	tensors := map[string]*array.AF32{}
	for _, n := range names {
		tensors[n] = array.MakeAF32(1)
	}
	if err := array.WriteSafeTensors(f, tensors); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestArch(t *testing.T) {
	for _, tc := range []struct {
		names []string
		want  string
	}{
		{[]string{"img_in.weight", "guidance_in.in_layer.weight"}, Flux},
		{[]string{"model.diffusion_model.img_in.weight"}, Flux},
		{[]string{"cap_embedder.1.weight", "x_embedder.weight"}, ZImage},
		{[]string{"model.diffusion_model.cap_embedder.1.weight"}, ZImage},
		{[]string{"something_else.weight"}, ""},
	} {
		got, err := Arch(writeCheckpoint(t, tc.names...))
		if tc.want == "" {
			if err == nil {
				t.Errorf("Arch(%v) = %q, want an error", tc.names, got)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Errorf("Arch(%v) = %q, %v; want %q", tc.names, got, err, tc.want)
		}
	}
}

func TestArchDirectory(t *testing.T) {
	for _, tc := range []struct {
		class string
		want  string
	}{
		{"ZImagePipeline", ZImage},
		{"FluxPipeline", ""},
	} {
		dir := t.TempDir()
		index := `{"_class_name": "` + tc.class + `"}`
		if err := os.WriteFile(filepath.Join(dir, "model_index.json"), []byte(index), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := Arch(dir)
		if tc.want == "" {
			if err == nil {
				t.Errorf("Arch(%s) = %q, want an error", tc.class, got)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Errorf("Arch(%s) = %q, %v; want %q", tc.class, got, err, tc.want)
		}
	}
}
