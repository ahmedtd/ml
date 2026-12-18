package qwen4

import (
	"fmt"
	"math"
	"testing"

	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// tinyPath has a model with random weights, in the checkpoint's formats, and
// what transformers computes with it. It's written by
// python/gen_qwen4_golden.py tiny, with the configuration in its metadata.
// QSA's choice matters for its last tokens, and its tokens include EOS,
// which resets PLE's n-grams.
const tinyPath = "testdata/tiny.safetensors"

func tinyConfig(t *testing.T, ref *array.SafeTensorsFile) Config {
	t.Helper()
	cfg, err := parseConfig([]byte(ref.Metadata["config"]))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestTinyMatchesTransformers(t *testing.T) {
	ref := golden.Open(t, tinyPath)
	cfg := tinyConfig(t, ref)
	if !cfg.qsaNeeded(20) {
		t.Fatalf("QSA's choice doesn't matter for the tiny model")
	}
	ids, _ := golden.Ints(t, ref, "input_ids")
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(acc, tinyPath, cfg, Options{})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			seen := map[string]bool{}
			m.Trace = func(name string, v *autograd.Value) error {
				key := "trace." + name
				if name == "out" {
					key = name
				}
				golden.Compare(t, ref, key, v, 0, 1e-4)
				seen[name] = true
				return nil
			}
			logits, err := m.append(ids, true)
			if err != nil {
				t.Fatal(err)
			}
			m.Trace = nil
			if len(seen) != cfg.Layers()+1 {
				t.Errorf("traced %d outputs, want %d", len(seen), cfg.Layers()+1)
			}
			golden.CompareArray(t, ref, "logits", logits, 0, 1e-4)

			// One token at a time, and in pieces, from the state.
			want, err := ref.ReadAF32("logits")
			if err != nil {
				t.Fatal(err)
			}
			V := cfg.VocabSize
			for _, pieces := range [][]int{{1}, {5, 3, 1}, {9, 2, 7}} {
				m.Truncate(0)
				for start, p := 0, 0; start < len(ids); p++ {
					end := min(start+pieces[p%len(pieces)], len(ids))
					got, err := m.Append(ids[start:end])
					if err != nil {
						t.Fatal(err)
					}
					compare(t, fmt.Sprintf("pieces %v, tokens to %d", pieces, end), got, want.V[(end-1)*V:end*V], 1e-4)
					start = end
				}
			}

			// Truncating replays the tokens before.
			m.Truncate(12)
			if m.Len() != 12 {
				t.Errorf("Len after Truncate(12) = %d", m.Len())
			}
			got, err := m.Append(ids[12:15])
			if err != nil {
				t.Fatal(err)
			}
			compare(t, "after Truncate", got, want.V[14*V:15*V], 1e-4)
			t.Logf("experts: %d uploads, %d hits", m.experts.Uploads, m.experts.Hits)
		})
	}
}

// compare checks got against want, relative to want's largest value.
func compare(t *testing.T, name string, got, want []float32, rtol float64) {
	t.Helper()
	var maxErr, maxAbs float64
	for i := range want {
		maxErr = max(maxErr, math.Abs(float64(got[i]-want[i])))
		maxAbs = max(maxAbs, math.Abs(float64(want[i])))
	}
	if !(maxErr <= rtol*maxAbs) {
		t.Errorf("%s: max |err| %g too large (max |golden| %g)", name, maxErr, maxAbs)
	}
}
