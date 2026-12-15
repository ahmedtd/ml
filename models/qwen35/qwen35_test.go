package qwen35

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// tinyPath has a model with random weights, and what transformers computes
// with it. It's written by python/gen_mossimage_golden.py tiny. tiny is its
// configuration.
const tinyPath = "testdata/tiny.safetensors"

var tiny = Config{
	VocabSize: 64, Width: 32, FF: 48, Eps: 1e-6,
	Full:  []bool{false, false, false, true},
	Heads: 4, KVHeads: 2, HeadDim: 32, RotaryDim: 8, Theta: 1e7,
	LinearKeyHeads: 2, LinearValueHeads: 4, LinearKeyDim: 8, LinearValueDim: 16, ConvKernel: 4,
}

func TestTinyMatchesTransformers(t *testing.T) {
	ref := golden.Open(t, tinyPath)
	ids, _ := golden.Ints(t, ref, "input_ids")
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(acc, tinyPath, tiny)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			seen := 0
			m.Trace = func(seq int, name string, v *autograd.Value) error {
				if seq == 0 {
					golden.Compare(t, ref, "trace."+name, v, 0, 1e-5)
					seen++
				}
				return nil
			}
			// A shorter sequence beside it must not change it.
			outs, err := m.Encode(ids, ids[:5])
			if err != nil {
				t.Fatal(err)
			}
			if seen != tiny.Layers() {
				t.Errorf("traced %d layers, want %d", seen, tiny.Layers())
			}
			golden.CompareArray(t, ref, "out", outs[0], 0, 1e-5)
			m.Trace = nil

			// Causal attention: a prefix's encoding is the start of the
			// whole's.
			want := array.MakeAF32(5, tiny.Width)
			copy(want.V, outs[0].V)
			compare(t, "prefix", outs[1], want, 1e-5)

			// Again, with other graphs in between.
			again, err := m.Encode(ids)
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareArray(t, ref, "out", again[0], 0, 1e-5)
		})
	}
}

func compare(t *testing.T, name string, got, want *array.AF32, rtol float32) {
	t.Helper()
	var maxErr, maxAbs float32
	for i := range want.V {
		maxErr = max(maxErr, abs(got.V[i]-want.V[i]))
		maxAbs = max(maxAbs, abs(want.V[i]))
	}
	if maxErr > rtol*maxAbs {
		t.Errorf("%s: max |err| %g, max |want| %g", name, maxErr, maxAbs)
	}
}

func abs(x float32) float32 { return max(x, -x) }

// releaseDir returns the MOSS-Image release's directory, or skips the test.
func releaseDir(t *testing.T) string {
	if d := os.Getenv("ML_MOSS_DIR"); d != "" {
		return d
	}
	d, err := hfhub.Snapshot("OpenMOSS-Team/MOSS-Image-Base")
	if err != nil {
		t.Skip(err)
	}
	return d
}

func TestLoadConfig(t *testing.T) {
	cfg, err := LoadConfig(filepath.Join(releaseDir(t), "text_encoder"))
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Equal(Qwen3_5_9B) {
		t.Errorf("LoadConfig = %+v, want %+v", cfg, Qwen3_5_9B)
	}
}

// TestMOSSImageEncoderMatchesTransformers checks MOSS-Image's text encoder
// against transformers in fp32, from python/gen_mossimage_golden.py text.
func TestMOSSImageEncoderMatchesTransformers(t *testing.T) {
	dir := filepath.Join(releaseDir(t), "text_encoder")
	ref := golden.OpenGolden(t, "mossimage_text.safetensors", "text (python/gen_mossimage_golden.py)")
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	defer acc.Close()
	m, err := Load(acc, dir, Qwen3_5_9B)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var seqs [][]int
	for i := 0; ; i++ {
		if _, ok := ref.Tensors[fmt.Sprintf("input_ids.%d", i)]; !ok {
			break
		}
		ids, _ := golden.Ints(t, ref, fmt.Sprintf("input_ids.%d", i))
		seqs = append(seqs, ids)
	}
	m.Trace = func(seq int, name string, v *autograd.Value) error {
		if seq == 0 {
			golden.Compare(t, ref, "trace."+name, v, 0, 1e-3)
		}
		return nil
	}
	outs, err := m.Encode(seqs...)
	if err != nil {
		t.Fatal(err)
	}
	for i, out := range outs {
		golden.CompareArray(t, ref, fmt.Sprintf("out.%d", i), out, 0, 1e-3)
	}
}
