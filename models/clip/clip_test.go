package clip

import (
	"math"
	"slices"
	"strconv"
	"testing"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// openInputs opens the checkpoint and the golden file written by
// python/gen_text_encoder_golden.py clip, or skips the test.
func openInputs(t *testing.T) (weights, ref *array.SafeTensorsFile) {
	return golden.OpenInputs(t, "clip_l.safetensors", "clip_l.safetensors", "clip")
}

// The golden inputs are what our tokenizer produces for the golden prompts.
func TestGoldenTokens(t *testing.T) {
	ref := golden.OpenGolden(t, "clip_l.safetensors", "clip")
	tok, err := bpe.NewCLIPTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	want := golden.Tokens(t, ref)
	for i, p := range golden.Prompts(t, ref) {
		if got := tok.EncodeContext(p); !slices.Equal(got, want[i]) {
			t.Errorf("EncodeContext(%q) = %v, want %v", p, got, want[i])
		}
	}
}

// TestMatchesReference checks every layer's output and the pooled output
// against PyTorch (HF CLIPTextModel, fp32 on CPU).
func TestMatchesReference(t *testing.T) {
	weights, ref := openInputs(t)
	tokens := golden.Tokens(t, ref)

	for name, acc := range golden.Accelerators(t) {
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
			if err := autograd.Infer(acc, roots); err != nil {
				t.Fatal(err)
			}
			defer autograd.Free(roots)
			for i := range g.Hidden {
				golden.Compare(t, ref, "hidden_states."+strconv.Itoa(i), g.Hidden[i], 1e-3, 1e-5)
			}
			golden.Compare(t, ref, "last_hidden_state", g.Last, 1e-3, 1e-5)
			golden.Compare(t, ref, "pooled", g.Pooled, 1e-3, 1e-5)
		})
	}
}

// With a causal mask, position i's outputs depend only on tokens 0..i, so a
// graph over a prefix of the sequence must reproduce the full graph's outputs
// at those positions. This checks the SeqLen < Context path (position
// embedding lookup, mask size, pooling index).
func TestPrefixMatchesFullSequence(t *testing.T) {
	weights, ref := openInputs(t)
	tokens := golden.Tokens(t, ref)
	const prefix = 8

	for name, acc := range golden.Accelerators(t) {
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
