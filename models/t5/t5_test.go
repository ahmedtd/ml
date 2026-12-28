package t5

import (
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/sentencepiece"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/golden"
)

const (
	checkpoint = "t5xxl_fp16.safetensors"
	goldenFile = "t5xxl.safetensors"
)

// HF's buckets for every key - query offset in a 256-token sequence.
func TestRelativePositionBucketsMatchHF(t *testing.T) {
	ref := goldendata.Open(t, goldenFile)
	want, _ := golden.Ints(t, ref, "relative_buckets")
	maxRel := (len(want) - 1) / 2
	for i, w := range want {
		rel := i - maxRel
		if got := RelativePositionBucket(rel, XXL.NumBuckets, XXL.MaxDistance); got != w {
			t.Errorf("RelativePositionBucket(%d) = %d, HF gives %d", rel, got, w)
		}
	}
}

// The golden inputs are what our tokenizer produces for the golden prompts.
func TestGoldenTokens(t *testing.T) {
	ref := goldendata.Open(t, goldenFile)
	tok, err := sentencepiece.NewT5Tokenizer()
	if err != nil {
		t.Fatal(err)
	}
	want := golden.Tokens(t, ref)
	for i, p := range golden.Prompts(t, ref)[:len(want)] {
		if got := tok.EncodeFlux(p); !slices.Equal(got, want[i]) {
			t.Errorf("EncodeFlux(%q) = %v, want %v", p, got, want[i])
		}
	}
}

// TestMatchesReference checks the encoder against PyTorch (HF T5EncoderModel,
// fp32 on CPU, from the same F16 weights). The GPU runs the whole model.
// simdops is single-threaded and takes over a minute per block for the
// golden batch, so the CPU runs only the first block, and not with -short.
func TestMatchesReference(t *testing.T) {
	weights, ref := goldendata.OpenInputs(t, checkpoint, goldenFile)
	tokens := golden.Tokens(t, ref)

	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			cfg := XXL
			check := []int{0, 1, 2, 23}
			if name == "simd" {
				if testing.Short() {
					t.Skip("slow on the CPU")
				}
				cfg.Layers = 1
				check = []int{0, 1}
			}

			start := time.Now()
			m, err := Load(weights, cfg)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("loaded %d blocks in %v", cfg.Layers, time.Since(start))

			g := m.Build(len(tokens), len(tokens[0]))
			roots := []*autograd.Value{}
			for _, i := range check {
				roots = append(roots, g.Hidden[i])
			}
			if cfg.Layers == XXL.Layers {
				roots = append(roots, g.Last)
			}
			defer autograd.Free(roots)

			if err := g.SetTokens(acc, tokens); err != nil {
				t.Fatal(err)
			}
			// The first Infer uploads the weights.
			start = time.Now()
			if err := autograd.Infer(acc, roots); err != nil {
				t.Fatal(err)
			}
			golden.Compare(t, ref, "hidden_states.0", g.Hidden[0], 0, 1e-6)
			t.Logf("first pass (including upload) %v", time.Since(start))

			if name != "simd" {
				start = time.Now()
				if err := autograd.Infer(acc, roots); err != nil {
					t.Fatal(err)
				}
				golden.Compare(t, ref, "hidden_states.0", g.Hidden[0], 0, 1e-6)
				t.Logf("second pass %v", time.Since(start))
			}

			var ms runtime.MemStats
			runtime.ReadMemStats(&ms)
			t.Logf("Go heap in use: %.1f GB", float64(ms.HeapInuse)/1e9)

			for _, i := range check[1:] {
				golden.Compare(t, ref, "hidden_states."+strconv.Itoa(i), g.Hidden[i], 0, 2e-5)
			}
			if cfg.Layers == XXL.Layers {
				// The final RMSNorm divides by each row's RMS, which is as
				// small as ~100 while the row's largest values are ~2e5
				// (where float32's spacing is 0.016). So the absolute
				// float32 error of the last block's output (~0.4, 1.6e-6
				// relative) becomes up to ~3e-3 after the norm (5e-4
				// relative to the output's largest value, 6.3).
				golden.Compare(t, ref, "last_hidden_state", g.Last, 0, 5e-4)
			}
		})
	}
}
