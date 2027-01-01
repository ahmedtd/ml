package gemma4

import (
	"fmt"
	"github.com/ahmedtd/ml/models/llm"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// testdata/tiny is a model with random weights, and greedy generation from
// it by HF transformers.
const tiny = "testdata/tiny"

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

func argmax(xs []float32) int {
	best := 0
	for i, x := range xs {
		if x > xs[best] {
			best = i
		}
	}
	return best
}

func TestTinyConfig(t *testing.T) {
	cfg, err := LoadConfig(tiny)
	if err != nil {
		t.Fatal(err)
	}
	want := Config{
		VocabSize: 96, Width: 32, FF: 48, Heads: 4, Eps: 1e-6,
		Global:  []bool{false, false, true, false, true},
		Window:  6,
		Sliding: Attention{KVHeads: 2, HeadDim: 8, Theta: 1e4, Rotated: 4},
		Full:    Attention{KVHeads: 1, HeadDim: 16, Theta: 1e6, Rotated: 4},
		KEqV:    true, Softcap: 30,
	}
	if fmt.Sprint(cfg) != fmt.Sprint(want) {
		t.Errorf("LoadConfig = %+v\nwant %+v", cfg, want)
	}
}

// TestTinyMatchesHF checks greedy generation, a token at a time after the
// prompt, against HF's.  The prompt is longer than the sliding window.
func TestTinyMatchesHF(t *testing.T) {
	ref := golden.Open(t, tiny+"/golden.safetensors")
	tokens, _ := golden.Ints(t, ref, "tokens")
	gen, _ := golden.Ints(t, ref, "generated")
	want := rows(t, ref, "logits")
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(acc, tiny, Options{FP32: true})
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

// TestCacheMatchesRecomputing checks that appending tokens in pieces gives
// what appending them all at once does.  With chunks of 4 tokens and a
// window of 6, the sliding caches hold 10 positions, so they shift every 4
// tokens, and going back more than a few tokens replays some.
func TestCacheMatchesRecomputing(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	tokens := make([]int, 600)
	for i := range tokens {
		tokens[i] = r.IntN(96)
	}
	// The pieces: a prompt, then tokens one at a time past the first
	// global cache size (256), then a long piece past the second (512),
	// then one more.
	pieces := [][2]int{{0, 23}}
	for i := 23; i < 270; i++ {
		pieces = append(pieces, [2]int{i, i + 1})
	}
	pieces = append(pieces, [2]int{270, 599}, [2]int{599, 600})
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			opts := Options{MaxContext: 610, FP32: true}
			m, err := Load(acc, tiny, opts)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			m.chunk = 4
			whole, err := Load(acc, tiny, opts)
			if err != nil {
				t.Fatal(err)
			}
			defer whole.Close()
			recompute := func(tokens []int) []float32 {
				t.Helper()
				whole.Truncate(0)
				want, err := whole.Append(tokens)
				if err != nil {
					t.Fatal(err)
				}
				return want
			}
			for _, p := range pieces {
				got, err := m.Append(tokens[p[0]:p[1]])
				if err != nil {
					t.Fatal(err)
				}
				if p[1]%25 != 0 && p[1] < 590 && p[1] > 30 {
					continue
				}
				compareLogits(t, fmt.Sprintf("after %d tokens", p[1]), got, recompute(tokens[:p[1]]), 1e-5)
			}
			if _, err := m.Append(tokens[:11]); err == nil {
				t.Error("Append past MaxContext succeeded")
			}

			// Going back, by less and more than the sliding caches hold,
			// and continuing differently, a few tokens at once and one at
			// a time.  Going back more than about a chunk runs the whole
			// context again, which is kept short to keep the test quick.
			m.Truncate(60)
			if _, err := m.Append(tokens[60:62]); err != nil {
				t.Fatal(err)
			}
			for _, back := range []int{2, 5, 9, 30, 62} {
				for _, n := range []int{1, 7} {
					keep := m.Len() - back
					m.Truncate(keep)
					var got []float32
					for i := 0; i < 7; i += n {
						if got, err = m.Append(tokens[20+i : 20+i+n]); err != nil {
							t.Fatal(err)
						}
					}
					want := recompute(slices.Concat(tokens[:keep], tokens[20:27]))
					// Metal rounds a little differently, and going back 9
					// differs by 1.01e-5 there.
					compareLogits(t, fmt.Sprintf("back %d, %d at a time", back, n), got, want, 2e-5)
					m.Truncate(m.Len() - 7)
					if _, err := m.Append(tokens[keep : keep+back]); err != nil {
						t.Fatal(err)
					}
				}
			}
		})
	}
}

// TestSlidingCacheGrows checks tokens appended one at a time as the sliding
// caches grow, with the global ones, to their full size, which is past 256
// tokens with the usual chunks, and then shift.
func TestSlidingCacheGrows(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	tokens := make([]int, 540)
	for i := range tokens {
		tokens[i] = r.IntN(96)
	}
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			var ms [2]*Model
			for i := range ms {
				m, err := Load(acc, tiny, Options{MaxContext: 600, FP32: true})
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				ms[i] = m
			}
			m, whole := ms[0], ms[1]
			if _, err := m.Append(tokens[:250]); err != nil {
				t.Fatal(err)
			}
			if got := m.cache.slidingSize; got != 256 {
				t.Errorf("after 250 tokens, the sliding caches hold %d, want 256", got)
			}
			for i := 250; i < len(tokens); i++ {
				got, err := m.Append(tokens[i : i+1])
				if err != nil {
					t.Fatal(err)
				}
				if i%40 != 0 && (i < 254 || i > 264) && (i < 510 || i > 520) {
					continue
				}
				whole.Truncate(0)
				want, err := whole.Append(tokens[:i+1])
				if err != nil {
					t.Fatal(err)
				}
				compareLogits(t, fmt.Sprintf("after %d tokens", i+1), got, want, 2e-5)
			}
			if got, want := m.cache.slidingSize, m.slidingSize(); got != want {
				t.Errorf("the sliding caches hold %d, want %d", got, want)
			}
		})
	}
}

// TestReplays checks that the context is run again only after going back
// further than the sliding caches hold.
func TestReplays(t *testing.T) {
	m, err := Load(golden.Accelerators(t)["simd"], tiny, Options{FP32: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	m.chunk = 4 // sliding caches of 10
	step := func(tokens []int, ran int) {
		t.Helper()
		before := m.ran
		if _, err := m.Append(tokens); err != nil {
			t.Fatal(err)
		}
		if got := m.ran - before; got != ran {
			t.Errorf("appending %d tokens at %d ran %d, want %d", len(tokens), m.Len()-len(tokens), got, ran)
		}
	}
	step(make([]int, 3), 3)
	m.Truncate(1) // within the first window, before anything is dropped
	step([]int{1, 2}, 2)
	for range 20 {
		step([]int{1}, 1)
	}
	step(make([]int, 9), 9)
	m.Truncate(m.Len() - 2)
	step([]int{1, 2}, 2)
	m.Truncate(m.Len() - 9)
	step([]int{1}, m.Len()+1) // the whole context, with the new token
}

func TestAppendErrors(t *testing.T) {
	acc := golden.Accelerators(t)["simd"]
	m, err := Load(acc, tiny, Options{FP32: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, tokens := range [][]int{nil, {96}, {-1}} {
		if _, err := m.Append(tokens); err == nil {
			t.Errorf("Append(%v) succeeded", tokens)
		}
	}
	m.Close()
	if _, err := m.Append([]int{1}); err == nil {
		t.Error("Append after Close succeeded")
	}
}

// TestLayersMatchHF checks the first 6 layers of the real model (5 sliding,
// 1 global), with the output layer, against HF's, after a prompt longer than
// the window and the sliding caches, and then a token at a time.
func TestLayersMatchHF(t *testing.T) {
	dir, err := DefaultDir()
	if err != nil {
		t.Skip(err)
	}
	ref := goldendata.Open(t, "gemma4_layers.safetensors")
	tokens, _ := golden.Ints(t, ref, "tokens")
	want := rows(t, ref, "logits")
	acc := golden.Accelerators(t)["wgpu"]
	if acc == nil {
		t.Skip("no GPU")
	}
	m, err := Load(acc, dir, Options{Layers: 6, FP32: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := len(tokens) - len(want) + 1
	next := tokens[:prompt]
	for i, w := range want {
		got, err := m.Append(next)
		if err != nil {
			t.Fatal(err)
		}
		golden.CompareRow(t, fmt.Sprintf("after %d tokens", prompt+i), got, w, 1e-4)
		if i+1 < len(want) {
			next = tokens[prompt+i : prompt+i+1]
		}
	}
}

// TestChatMatchesHF runs the whole model on chat prompts, and checks its
// predictions against HF's, which runs in bf16 with the same rounded weights.
// Each step is given HF's
// token, so that one disagreement doesn't change what follows, until the
// end of the turn.  bf16 is only roughly what this package computes in
// fp32, so the logits agree to about 2%, and the chosen tokens where
// HF's choice is clear.  It runs in fp32, and with the prompts in bf16 (see
// llm.PromptBF16), as HF's are.
func TestChatMatchesHF(t *testing.T) {
	dir, err := DefaultDir()
	if err != nil {
		t.Skip(err)
	}
	t.Run("fp32", func(t *testing.T) {
		acc := golden.Accelerators(t)["wgpu"]
		if acc == nil {
			t.Skip("no GPU")
		}
		testChatMatchesHF(t, acc, dir, Options{FP32: true})
	})
	t.Run("bf16", func(t *testing.T) {
		testChatMatchesHF(t, golden.BF16(t), dir, Options{})
	})
}

func testChatMatchesHF(t *testing.T, acc toolbox.Accelerator, dir string, opts Options) {
	ref := goldendata.Open(t, "gemma4_chat.safetensors")
	m, err := Load(acc, dir, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const endOfTurn = 106
	for i := 0; ; i++ {
		if !golden.Has(ref, fmt.Sprintf("prompt%d", i)) {
			if i == 0 {
				t.Fatal("no prompts")
			}
			break
		}
		prompt, _ := golden.Ints(t, ref, fmt.Sprintf("prompt%d", i))
		gen, _ := golden.Ints(t, ref, fmt.Sprintf("generated%d", i))
		want := rows(t, ref, fmt.Sprintf("logits%d", i))
		m.Truncate(0)
		next := prompt
		var worst float64
		for j, w := range want {
			got, err := m.Append(next)
			if err != nil {
				t.Fatal(err)
			}
			name := fmt.Sprintf("chat %d, step %d", i, j)
			golden.CompareRow(t, name, got, w, 0.03)
			maxErr, maxAbs := w.Errors(got)
			worst = max(worst, maxErr/maxAbs)
			// The sample of each row has its largest values.
			sorted := slices.Sorted(slices.Values(w.V))
			if margin := sorted[len(sorted)-1] - sorted[len(sorted)-2]; margin > 1 && argmax(got) != gen[j] {
				t.Errorf("%s: token %d, HF %d by a margin of %.2f", name, argmax(got), gen[j], margin)
			}
			if gen[j] == endOfTurn {
				break
			}
			next = gen[j : j+1]
		}
		t.Logf("chat %d: %d prompt tokens, worst relative error %.1e", i, len(prompt), worst)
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
			tokens[i][j] = r.IntN(96)
		}
	}
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Load(acc, tiny, Options{MaxContext: 600, FP32: true})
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
