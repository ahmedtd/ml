package auto

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
)

// writeCheckpoint writes a .safetensors file with a tiny tensor of each name.
func writeCheckpoint(t *testing.T, file string, names ...string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), file)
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
		file  string
		names []string
		want  string
	}{
		{"flux1-dev.safetensors", []string{"img_in.weight", "guidance_in.in_layer.weight"}, Flux},
		{"finetune.safetensors", []string{"model.diffusion_model.img_in.weight"}, Flux},
		{"z_image_turbo_bf16.safetensors", []string{"cap_embedder.1.weight", "x_embedder.weight"}, ZImageTurbo},
		{"MyTurboMix.safetensors", []string{"model.diffusion_model.cap_embedder.1.weight"}, ZImageTurbo},
		{"z_image_bf16.safetensors", []string{"cap_embedder.1.weight"}, ZImageBase},
		{"model.safetensors", []string{"something_else.weight"}, ""},
		{"moss_image.safetensors", []string{"shared_block_modulation.weight"}, ""},
	} {
		got, err := Arch(writeCheckpoint(t, tc.file, tc.names...))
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
		class, scheduler string
		want             string
	}{
		{"ZImagePipeline", `{"shift": 3.0}`, ZImageTurbo},
		{"ZImagePipeline", `{"shift": 6.0}`, ZImageBase},
		{"ZImagePipeline", `{"shift": 4.0}`, ""},
		{"ZImagePipeline", "", ""},
		{"FluxPipeline", `{"shift": 3.0}`, ""},
		{"MOSSImagePipeline", `{"shift": 5.0}`, MOSSImage},
	} {
		dir := t.TempDir()
		index := `{"_class_name": "` + tc.class + `"}`
		if err := os.WriteFile(filepath.Join(dir, "model_index.json"), []byte(index), 0o644); err != nil {
			t.Fatal(err)
		}
		if tc.scheduler != "" {
			if err := os.Mkdir(filepath.Join(dir, "scheduler"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), []byte(tc.scheduler), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		got, err := Arch(dir)
		if tc.want == "" {
			if err == nil {
				t.Errorf("Arch(%s, %s) = %q, want an error", tc.class, tc.scheduler, got)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Errorf("Arch(%s, %s) = %q, %v; want %q", tc.class, tc.scheduler, got, err, tc.want)
		}
	}
}
