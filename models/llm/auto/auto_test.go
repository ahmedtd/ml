package auto

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/toolbox/gguf"
)

func TestMaxContext(t *testing.T) {
	for _, tc := range []struct{ asked, longest, want int }{
		{0, 262144, 8192},
		{0, 0, 8192},
		{0, 4096, 4096},
		{LongestContext, 262144, 262144},
		{100000, 262144, 100000},
		{100000, 40960, 40960},
		{100000, 0, 100000},
	} {
		if got, err := (Options{MaxContext: tc.asked}).maxContext(tc.longest); got != tc.want || err != nil {
			t.Errorf("%+v: %d, %v", tc, got, err)
		}
	}
	if _, err := (Options{MaxContext: LongestContext}).maxContext(0); err == nil {
		t.Error("LongestContext, when that isn't known, succeeded")
	}
}

func TestLongestContext(t *testing.T) {
	for config, want := range map[string]int{
		`{"max_position_embeddings": 40960}`:                   40960,
		`{"text_config": {"max_position_embeddings": 262144}}`: 262144,
		`{}`: 0,
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
			t.Fatal(err)
		}
		if got, err := longestContext(dir); got != want || err != nil {
			t.Errorf("%s: %d, %v", config, got, err)
		}
	}
}

func TestGGUFSampler(t *testing.T) {
	for _, tc := range []struct {
		kv   map[string]any
		want llm.Sampler
	}{
		{nil, llm.Sampler{Temperature: 1, TopK: 64, TopP: 0.95}},
		{map[string]any{
			"general.sampling.temp":  float64(float32(0.7)),
			"general.sampling.top_k": int64(20),
			"general.sampling.top_p": float64(float32(0.8)),
		}, llm.Sampler{Temperature: 0.7, TopK: 20, TopP: 0.8}},
	} {
		if got := ggufSampler(&gguf.File{KV: tc.kv}); got != tc.want {
			t.Errorf("%v: %+v, want %+v", tc.kv, got, tc.want)
		}
	}
}

func TestProjector(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "model.gguf")
	if got := projector(model); got != "" {
		t.Errorf("without one: %q", got)
	}
	for _, name := range []string{"mmproj-F32.gguf", "mmproj-F16.gguf"} {
		want := filepath.Join(dir, name)
		if err := os.WriteFile(want, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		if got := projector(model); got != want {
			t.Errorf("got %q, want %q", got, want)
		}
	}
}
