package qwen3

import (
	"encoding/json"
	"fmt"
	"github.com/ahmedtd/ml/models/llm"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// tinyLM is the configuration of testdata/tiny_lm.safetensors, which has a
// model with random weights, and greedy generation from it by HF
// transformers.
var tinyLM = func() Config {
	c := tiny
	c.Head = true
	// The tests compare with float32 references, or check exact agreement.
	c.FP32 = true
	return c
}()

// compareLogits checks one step's logits against the reference, relative to
// their largest magnitude.
func compareLogits(t *testing.T, name string, got, want []float32, rtol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d logits, want %d", name, len(got), len(want))
	}
	var maxErr, maxAbs float64
	for i := range want {
		maxErr = max(maxErr, math.Abs(float64(got[i]-want[i])))
		maxAbs = max(maxAbs, math.Abs(float64(want[i])))
	}
	if maxErr > rtol*maxAbs || math.IsNaN(maxErr) {
		t.Errorf("%s: max |err| %.3g, max |logit| %.3g", name, maxErr, maxAbs)
	}
}

// rows splits a (steps, vocab) reference into steps.
func rows(t *testing.T, f *array.SafeTensorsFile, name string) []*golden.Tensor {
	t.Helper()
	return golden.Read(t, f, name).Rows()
}

// TestTinyLMMatchesHF checks greedy generation, a token at a time after the
// prompt, against HF's.
func TestTinyLMMatchesHF(t *testing.T) {
	const path = "testdata/tiny_lm.safetensors"
	ref := golden.Open(t, path)
	tokens, _ := golden.Ints(t, ref, "tokens")
	gen, _ := golden.Ints(t, ref, "generated")
	want := rows(t, ref, "logits")
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(acc, path, tinyLM)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			next := tokens
			for i, w := range want {
				logits, err := m.Append(next)
				if err != nil {
					t.Fatal(err)
				}
				golden.CompareRow(t, fmt.Sprintf("step %d", i), logits, w, 1e-5)
				if got := argmax(logits); got != gen[i] {
					t.Errorf("step %d: greedy token %d, HF %d", i, got, gen[i])
				}
				next = gen[i : i+1]
			}
			if got, want := m.Len(), len(tokens)+len(gen)-1; got != want {
				t.Errorf("Len() = %d, want %d", got, want)
			}
		})
	}
}

func argmax(xs []float32) int {
	best := 0
	for i, x := range xs {
		if x > xs[best] {
			best = i
		}
	}
	return best
}

// TestCacheMatchesRecomputing checks that appending tokens in pieces, which
// grows the cache twice, gives what appending them all at once does.
func TestCacheMatchesRecomputing(t *testing.T) {
	const path = "testdata/tiny_lm.safetensors"
	r := rand.New(rand.NewPCG(1, 2))
	tokens := make([]int, 700)
	for i := range tokens {
		tokens[i] = r.IntN(tinyLM.VocabSize)
	}
	// The pieces: a prompt, then tokens one at a time past the first cache
	// size (256), then a long piece past the second (512), then one more.
	pieces := [][2]int{{0, 100}}
	for i := 100; i < 300; i++ {
		pieces = append(pieces, [2]int{i, i + 1})
	}
	pieces = append(pieces, [2]int{300, 699}, [2]int{699, 700})
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			cfg := tinyLM
			cfg.MaxContext = 700
			m, err := Load(acc, path, cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			whole, err := Load(acc, path, cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer whole.Close()
			for _, p := range pieces {
				got, err := m.Append(tokens[p[0]:p[1]])
				if err != nil {
					t.Fatal(err)
				}
				if p[1]%50 != 0 && p[1] < 690 {
					continue
				}
				whole.Truncate(0)
				want, err := whole.Append(tokens[:p[1]])
				if err != nil {
					t.Fatal(err)
				}
				compareLogits(t, fmt.Sprintf("after %d tokens", p[1]), got, want, 1e-5)
			}
			if _, err := m.Append(tokens[:1]); err == nil {
				t.Error("Append past MaxContext succeeded")
			}

			// Going back and continuing differently.
			m.Truncate(10)
			got, err := m.Append(tokens[20:30])
			if err != nil {
				t.Fatal(err)
			}
			whole.Truncate(0)
			want, err := whole.Append(slices.Concat(tokens[:10], tokens[20:30]))
			if err != nil {
				t.Fatal(err)
			}
			compareLogits(t, "after Truncate", got, want, 1e-5)

			// And a token at a time, from the start and after Truncate,
			// which must leave no trace of what it dropped.
			for _, start := range []int{0, 5} {
				m.Truncate(start)
				for i := start; i < 15; i++ {
					if got, err = m.Append(tokens[i : i+1]); err != nil {
						t.Fatal(err)
					}
				}
				whole.Truncate(0)
				if want, err = whole.Append(tokens[:15]); err != nil {
					t.Fatal(err)
				}
				compareLogits(t, fmt.Sprintf("a token at a time from %d", start), got, want, 1e-5)
			}
		})
	}
}

func TestAppendErrors(t *testing.T) {
	acc := golden.Accelerators(t)["simd"]
	enc, err := Load(acc, "testdata/tiny.safetensors", tiny)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	if _, err := enc.Append([]int{1}); err == nil {
		t.Error("Append without Head succeeded")
	}
	m, err := Load(acc, "testdata/tiny_lm.safetensors", tinyLM)
	if err != nil {
		t.Fatal(err)
	}
	for _, tokens := range [][]int{nil, {50}, {-1}} {
		if _, err := m.Append(tokens); err == nil {
			t.Errorf("Append(%v) succeeded", tokens)
		}
	}
	m.Close()
	if _, err := m.Append([]int{1}); err == nil {
		t.Error("Append succeeded after Close")
	}
}

// TestChatMatchesHF checks Qwen3-4B against HF transformers (fp32 on the
// CPU), on the GPU: the prompts' tokens, and the logits of each step of
// greedy generation, given HF's tokens so far.  It runs in fp32, and with the
// prompts in bf16 (see llm.PromptBF16), which changes the logits by about
// 0.4%.
func TestChatMatchesHF(t *testing.T) {
	path := qwen3_4BDir(t)
	t.Run("fp32", func(t *testing.T) {
		acc, ok := golden.Accelerators(t)["wgpu"]
		if !ok {
			t.Skip("no GPU")
		}
		cfg := Qwen3_4B
		cfg.FP32 = true
		testChatMatchesHF(t, acc, path, cfg, 1e-4)
	})
	t.Run("bf16", func(t *testing.T) {
		testChatMatchesHF(t, golden.BF16(t), path, Qwen3_4B, 1e-2)
	})
}

func testChatMatchesHF(t *testing.T, acc toolbox.Accelerator, path string, cfg Config, rtol float64) {
	ref := goldendata.Open(t, "qwen3_chat.safetensors")
	data, err := os.ReadFile(filepath.Join(goldendata.Dir(), "qwen3_chat.json"))
	if err != nil {
		t.Fatal(err)
	}
	var texts []struct{ Prompt, Reply string }
	if err := json.Unmarshal(data, &texts); err != nil {
		t.Fatal(err)
	}
	tok, err := bpe.NewQwenTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load(acc, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for i, text := range texts {
		tokens, _ := golden.Ints(t, ref, fmt.Sprintf("tokens.%d", i))
		gen, _ := golden.Ints(t, ref, fmt.Sprintf("generated.%d", i))
		want := rows(t, ref, fmt.Sprintf("logits.%d", i))
		if got := tok.Encode(text.Prompt); !slices.Equal(got, tokens) {
			t.Errorf("case %d: tokens %v, HF %v", i, got, tokens)
		}
		if got := string(tok.Decode(gen)); got != text.Reply {
			t.Errorf("case %d: decoded reply %q, HF %q", i, got, text.Reply)
		}
		m.Truncate(0)
		next := tokens
		var worst float64
		for j, w := range want {
			logits, err := m.Append(next)
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareRow(t, fmt.Sprintf("case %d step %d", i, j), logits, w, rtol)
			maxErr, maxAbs := w.Errors(logits)
			worst = max(worst, maxErr/maxAbs)
			// Greedy choices agree unless HF's top two are within the
			// error. The sample of each row has HF's top logits, so a
			// choice outside it is wrong.
			got := argmax(logits)
			wantGot, ok := w.At(got)
			wantGen, _ := w.At(gen[j])
			if got != gen[j] && (!ok || wantGen-wantGot > float32(2*maxErr)) {
				t.Errorf("case %d step %d: greedy token %d, HF %d", i, j, got, gen[j])
			}
			next = gen[j : j+1]
		}
		t.Logf("case %d: %d prompt tokens, %d steps, worst relative error %.1e; reply %q", i, len(tokens), len(want), worst, text.Reply)
	}
}

// BenchmarkDecode times Qwen3-4B's steps of one token on the GPU, after
// contexts of several lengths. Run it with -benchtime of a few tens of
// steps (30x), since each adds to the context.
func BenchmarkDecode(b *testing.B) {
	dir := qwen3_4BDir(b)
	accs := golden.Accelerators(b)
	for _, name := range []string{"metal", "wgpu"} {
		if acc, ok := accs[name]; ok {
			b.Run(name, func(b *testing.B) { benchmarkDecode(b, acc, dir) })
		}
	}
}

func benchmarkDecode(b *testing.B, acc toolbox.Accelerator, dir string) {
	m, err := Load(acc, dir, Qwen3_4B)
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	r := rand.New(rand.NewPCG(1, 2))
	tokens := func(n int) []int {
		ts := make([]int, n)
		for i := range ts {
			ts[i] = r.IntN(150000)
		}
		return ts
	}
	// Away from the cache sizes (powers of 2), so that it doesn't grow.
	for _, n := range []int{16, 300, 900, 3800} {
		b.Run(fmt.Sprintf("context=%d", n), func(b *testing.B) {
			m.Truncate(0)
			if _, err := m.Append(tokens(n)); err != nil {
				b.Fatal(err)
			}
			// Warm up: the step's graph, and the cache of its size.
			if _, err := m.Append(tokens(1)); err != nil {
				b.Fatal(err)
			}
			// Each step is at the next position, as in generation.
			b.ResetTimer()
			for range b.N {
				if _, err := m.Append(tokens(1)); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(b.N)/b.Elapsed().Seconds(), "tok/s")
		})
	}
}

// TestNewContext checks that contexts don't affect each other, when they take
// turns, and past the first size of their caches, or after others are closed.
func TestNewContext(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	tokens := make([][]int, 3)
	for i := range tokens {
		tokens[i] = make([]int, 290+10*i)
		for j := range tokens[i] {
			tokens[i][j] = r.IntN(tinyLM.VocabSize)
		}
	}
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(acc, "testdata/tiny_lm.safetensors", tinyLM)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			// The model's own context is one of them.
			models := []llm.Model{m, m.NewContext(), m.NewContext()}
			defer models[2].(llm.Context).Close()
			var got [3][]float32
			for start := 0; start < 310; {
				// A prompt, and then a token at a time.
				end := max(start+1, 240)
				for i, c := range models {
					if start >= len(tokens[i]) {
						continue
					}
					if got[i], err = c.Append(tokens[i][start:min(end, len(tokens[i]))]); err != nil {
						t.Fatal(err)
					}
				}
				start = end
			}
			// Closing one leaves the others.
			models[1].(llm.Context).Close()
			fresh := m.NewContext()
			defer fresh.Close()
			for i := range tokens {
				fresh.Truncate(0)
				want, err := fresh.Append(tokens[i])
				if err != nil {
					t.Fatal(err)
				}
				compareLogits(t, fmt.Sprintf("context %d", i), got[i], want, 2e-5)
			}
			more, err := models[2].Append([]int{1})
			if err != nil {
				t.Fatal(err)
			}
			want, err := fresh.Append([]int{1})
			if err != nil {
				t.Fatal(err)
			}
			compareLogits(t, "going on", more, want, 2e-5)
			if _, err := models[1].Append([]int{1}); err == nil {
				t.Error("a closed context can be used")
			}
		})
	}
}
