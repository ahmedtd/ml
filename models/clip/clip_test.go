package clip

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// The golden file is written by python/gen_text_encoder_golden.py clip.
const goldenPath = "../../testdata/golden/clip_l.safetensors"

func openSafeTensors(t *testing.T, path string) *array.SafeTensorsFile {
	t.Helper()
	fh, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { fh.Close() })
	f, err := array.OpenSafeTensors(fh)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return f
}

// openInputs opens the checkpoint and golden file, or skips the test if
// they're not available.
func openInputs(t *testing.T) (weights, golden *array.SafeTensorsFile) {
	dir := os.Getenv("ML_TEXT_ENCODERS_DIR")
	if dir == "" {
		t.Skip("ML_TEXT_ENCODERS_DIR not set")
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("%v; run python/gen_text_encoder_golden.py clip", err)
	}
	return openSafeTensors(t, filepath.Join(dir, "clip_l.safetensors")), openSafeTensors(t, goldenPath)
}

func goldenTokens(t *testing.T, golden *array.SafeTensorsFile) [][]int {
	t.Helper()
	info := golden.Tensors["input_ids"]
	if info.DType != "I32" || len(info.Shape) != 2 {
		t.Fatalf("input_ids is %s %v, want I32 rank 2", info.DType, info.Shape)
	}
	raw := make([]byte, 4*info.NumElements())
	if err := golden.ReadBytes("input_ids", raw); err != nil {
		t.Fatal(err)
	}
	var out [][]int
	for b := range info.Shape[0] {
		var seq []int
		for i := range info.Shape[1] {
			seq = append(seq, int(int32(binary.LittleEndian.Uint32(raw[4*(b*info.Shape[1]+i):]))))
		}
		out = append(out, seq)
	}
	return out
}

func accelerators(t *testing.T) map[string]toolbox.Accelerator {
	accs := map[string]toolbox.Accelerator{"simd": simdops.Accelerator{}}
	wacc, err := wgpuops.NewAccelerator(nil)
	if errors.Is(err, wgpuops.ErrNoAdapter) {
		t.Logf("Skipping wgpu accelerator: %v", err)
	} else if err != nil {
		t.Fatalf("wgpuops.NewAccelerator: %v", err)
	} else {
		t.Cleanup(wacc.Close)
		accs["wgpu"] = wacc
	}
	return accs
}

// The golden inputs are what our tokenizer produces for the golden prompts.
func TestGoldenTokens(t *testing.T) {
	_, golden := openInputs(t)
	var prompts []string
	if err := json.Unmarshal([]byte(golden.Metadata["prompts"]), &prompts); err != nil {
		t.Fatalf("prompts metadata: %v", err)
	}
	tok, err := bpe.NewCLIPTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	want := goldenTokens(t, golden)
	for i, p := range prompts {
		if got := tok.EncodeContext(p); !slices.Equal(got, want[i]) {
			t.Errorf("EncodeContext(%q) = %v, want %v", p, got, want[i])
		}
	}
}

// TestMatchesReference checks every layer's output and the pooled output
// against PyTorch (HF CLIPTextModel, fp32 on CPU).
func TestMatchesReference(t *testing.T) {
	weights, golden := openInputs(t)
	tokens := goldenTokens(t, golden)

	for name, acc := range accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(weights, CLIPL)
			if err != nil {
				t.Fatal(err)
			}
			g := m.Build(len(tokens), len(tokens[0]))
			outs := map[string]*autograd.Value{"pooled": g.Pooled, "last_hidden_state": g.Last}
			for i, h := range g.Hidden {
				outs["hidden_states."+strconv.Itoa(i)] = h
			}
			var roots []*autograd.Value
			for _, v := range outs {
				roots = append(roots, v)
			}
			if err := g.SetTokens(acc, tokens); err != nil {
				t.Fatal(err)
			}
			if err := autograd.ForwardEvaluate(acc, roots); err != nil {
				t.Fatal(err)
			}
			defer autograd.Free(roots)

			for _, key := range slices.Sorted(maps.Keys(outs)) {
				v := outs[key]
				want, err := golden.ReadAF32(key)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(want.Shape, v.Shape) {
					t.Fatalf("%s: shape %v, golden %v", key, v.Shape, want.Shape)
				}
				got := &array.AF32{V: make([]float32, tensor.Size(v.Shape)), Shape: v.Shape}
				if err := v.Get(got); err != nil {
					t.Fatal(err)
				}
				// Errors grow with the magnitude of the activations (CLIP
				// has a few outlier features in the hundreds), so compare
				// relative to the largest value in the tensor.
				var maxErr, maxAbs float64
				for i := range want.V {
					maxErr = math.Max(maxErr, math.Abs(float64(got.V[i]-want.V[i])))
					maxAbs = math.Max(maxAbs, math.Abs(float64(want.V[i])))
				}
				t.Logf("%-18s max |err| %.2e, max |want| %.1f", key, maxErr, maxAbs)
				if maxErr > 1e-3+1e-5*maxAbs {
					t.Errorf("%s: max |err| %g too large (max |want| %g)", key, maxErr, maxAbs)
				}
			}
		})
	}
}


// With a causal mask, position i's outputs depend only on tokens 0..i, so a
// graph over a prefix of the sequence must reproduce the full graph's outputs
// at those positions. This checks the SeqLen < Context path (position
// embedding lookup, mask size, pooling index).
func TestPrefixMatchesFullSequence(t *testing.T) {
	weights, golden := openInputs(t)
	tokens := goldenTokens(t, golden)
	const prefix = 8

	for name, acc := range accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(weights, CLIPL)
			if err != nil {
				t.Fatal(err)
			}
			full, short := m.Build(len(tokens), len(tokens[0])), m.Build(len(tokens), prefix)
			var shortTokens [][]int
			for _, seq := range tokens {
				shortTokens = append(shortTokens, seq[:prefix])
			}
			roots := []*autograd.Value{full.Last, full.Pooled, short.Last, short.Pooled}
			defer autograd.Free(roots)
			if err := full.SetTokens(acc, tokens); err != nil {
				t.Fatal(err)
			}
			if err := short.SetTokens(acc, shortTokens); err != nil {
				t.Fatal(err)
			}
			if err := autograd.ForwardEvaluate(acc, roots); err != nil {
				t.Fatal(err)
			}
			get := func(v *autograd.Value) []float32 {
				a := &array.AF32{V: make([]float32, tensor.Size(v.Shape)), Shape: v.Shape}
				if err := v.Get(a); err != nil {
					t.Fatal(err)
				}
				return a.V
			}
			fullLast, shortLast := get(full.Last), get(short.Last)
			w := CLIPL.Width
			for b := range tokens {
				for i := range prefix * w {
					f, s := fullLast[(b*full.SeqLen)*w+i], shortLast[(b*prefix)*w+i]
					if math.Abs(float64(f-s)) > 1e-4*(1+math.Abs(float64(f))) {
						t.Fatalf("Last[%d, %d, %d] = %v with %d tokens, %v with %d", b, i/w, i%w, s, prefix, f, full.SeqLen)
					}
				}
			}
			// Every golden prompt that ends within the prefix pools at the
			// same position either way.
			fullPooled, shortPooled := get(full.Pooled), get(short.Pooled)
			for b, seq := range tokens {
				if slices.Index(seq, CLIPL.EndToken) >= prefix {
					continue
				}
				for i := range w {
					if f, s := fullPooled[b*w+i], shortPooled[b*w+i]; math.Abs(float64(f-s)) > 1e-4*(1+math.Abs(float64(f))) {
						t.Fatalf("Pooled[%d, %d] = %v with %d tokens, %v with %d", b, i, s, prefix, f, full.SeqLen)
					}
				}
			}
		})
	}
}
