package qwen3

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/ahmedtd/ml/models/internal/golden"
)

// tiny is the configuration of testdata/tiny.safetensors, which has a model
// with random weights, and ComfyUI's outputs for it. It's written by
// python/gen_zimage_golden.py tiny.
var tiny = Config{VocabSize: 50, Width: 24, FF: 40, Heads: 6, KVHeads: 2, HeadDim: 8, Layers: 3, Theta: 1e6, Eps: 1e-6}

func TestTinyMatchesComfyUI(t *testing.T) {
	const path = "testdata/tiny.safetensors"
	ref := golden.Open(t, path)
	tokens, _ := golden.Ints(t, ref, "tokens")
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			e, err := Load(acc, path, tiny)
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			g, err := e.encode(tokens, 1, 2, 3)
			if err != nil {
				t.Fatal(err)
			}
			for _, i := range []int{1, 2, 3} {
				golden.Compare(t, ref, fmt.Sprintf("hidden.%d", i), g.hidden[i], 0, 2e-6)
			}
		})
	}
}

func TestErrors(t *testing.T) {
	const path = "testdata/tiny.safetensors"
	acc := golden.Accelerators(t)["simd"]
	wrong := tiny
	wrong.Layers = 4
	if _, err := Load(acc, path, wrong); err == nil {
		t.Error("Load with too many layers succeeded")
	}
	wrong = tiny
	wrong.FF = 41
	if _, err := Load(acc, path, wrong); err == nil {
		t.Error("Load with the wrong FF size succeeded")
	}
	e, err := Load(acc, path, tiny)
	if err != nil {
		t.Fatal(err)
	}
	for _, tokens := range [][]int{nil, {50}, {-1}} {
		if _, err := e.Encode(tokens); err == nil {
			t.Errorf("Encode(%v) succeeded", tokens)
		}
	}
	e.Close()
	if _, err := e.Encode([]int{1}); err == nil {
		t.Error("Encode succeeded after Close")
	}
}

// qwen3_4BDir returns the directory of Qwen/Qwen3-4B (see DefaultDir), or
// skips the test if it isn't there.
func qwen3_4BDir(t testing.TB) string {
	t.Helper()
	dir, err := DefaultDir()
	if err != nil {
		t.Skip(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skip(err)
	}
	return dir
}

// TestMatchesComfyUI checks Qwen3-4B against ComfyUI's text encoding for
// Z-Image (fp32 on the CPU), on the GPU. ComfyUI's qwen_3_4b.safetensors
// differs from Qwen/Qwen3-4B only in the last layer, which Z-Image doesn't
// use.
func TestMatchesComfyUI(t *testing.T) {
	path := qwen3_4BDir(t)
	refPath := filepath.Join(golden.Dir(), "zimage_text.safetensors")
	if _, err := os.Stat(refPath); err != nil {
		t.Skipf("%v; run python/gen_zimage_golden.py text", err)
	}
	ref := golden.Open(t, refPath)
	acc, ok := golden.Accelerators(t)["wgpu"]
	if !ok {
		t.Skip("no GPU")
	}
	e, err := Load(acc, path, ZImage)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for i := 0; ; i++ {
		if _, ok := ref.Tensors[fmt.Sprintf("tokens.%d", i)]; !ok {
			if i == 0 {
				t.Fatal("no cases")
			}
			break
		}
		tokens, _ := golden.Ints(t, ref, fmt.Sprintf("tokens.%d", i))
		out, err := e.Encode(tokens)
		if err != nil {
			t.Fatal(err)
		}
		golden.CompareArray(t, ref, fmt.Sprintf("txt.%d", i), out, 0, 1e-4)
	}
}
