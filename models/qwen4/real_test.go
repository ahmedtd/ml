package qwen4

import (
	"fmt"
	"github.com/ahmedtd/ml/models/llm"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/golden"
	"github.com/ahmedtd/ml/toolbox/vkops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// newGPU returns the GPU accelerator to run the real model on: wgpuops's, or
// with $ML_GPU set to "vulkan", vkops's.  It skips the test if there's none.
func newGPU(tb testing.TB) toolbox.Accelerator {
	tb.Helper()
	if os.Getenv("ML_GPU") == "vulkan" {
		acc, err := vkops.NewAccelerator(nil)
		if err != nil {
			tb.Skip(err)
		}
		tb.Cleanup(acc.Close)
		return acc
	}
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		tb.Skip(err)
	}
	tb.Cleanup(acc.Close)
	return acc
}

// realDir returns Qwen4-35B-A3B-FP8's directory, or skips the test.
func realDir(t *testing.T) string {
	if d := os.Getenv("ML_QWEN4_DIR"); d != "" {
		return d
	}
	d, err := hfhub.Snapshot("Qwen/Qwen4-35B-A3B-FP8")
	if err != nil {
		t.Skip(err)
	}
	return d
}

func TestLoadConfig(t *testing.T) {
	cfg, err := LoadConfig(realDir(t))
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Equal(Qwen4_35B_A3B) {
		t.Errorf("LoadConfig = %+v, want %+v", cfg, Qwen4_35B_A3B)
	}
}

// TestRealMatchesTransformers checks Qwen4-35B-A3B-FP8 against transformers
// in fp32: each layer's output, the final mixer's, and the logits of every
// token of the prompt; and then the logits of its last tokens run one at a
// time. (Both track transformers in float64 to about 1e-5.)
func TestRealMatchesTransformers(t *testing.T) {
	if testing.Short() {
		t.Skip("loads a 35B model")
	}
	dir := realDir(t)
	ref := goldendata.Open(t, "qwen4_real.safetensors")
	ids, _ := golden.Ints(t, ref, "input_ids")
	acc := newGPU(t)
	m, err := Load(acc, dir, Qwen4_35B_A3B, Options{FP32: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	m.Trace = func(name string, v *autograd.Value) error {
		key := "trace." + name
		if name == "out" {
			key = name
		}
		golden.Compare(t, ref, key, v, 0, 1e-4)
		return nil
	}
	logits, err := m.append(ids, true)
	if err != nil {
		t.Fatal(err)
	}
	m.Trace = nil
	golden.CompareArray(t, ref, "logits", logits, 0, 1e-4)

	want := golden.Read(t, ref, "logits").Rows()
	m.Truncate(len(ids) - 4)
	for end := len(ids) - 3; end <= len(ids); end++ {
		got, err := m.Append(ids[end-1 : end])
		if err != nil {
			t.Fatal(err)
		}
		golden.CompareRow(t, "one at a time", got, want[end-1], 1e-4)
	}
	t.Logf("experts: %d uploads, %d hits", m.experts.Uploads, m.experts.Hits)
}

// TestRealBF16 is TestRealMatchesTransformers with the prompt in bf16 (see
// llm.PromptBF16), on vkops.  The rounding's error grows through the layers,
// from 0.2% after the first to 14% of the largest value after the last, in
// jumps where (presumably) a token's choice of experts changes; the logits
// of some tokens are off by 30% of the largest.  So this checks only that
// the most likely tokens agree where transformers' choice is clear, and that
// the logits are roughly right.
func TestRealBF16(t *testing.T) {
	if testing.Short() {
		t.Skip("loads a 35B model")
	}
	dir := realDir(t)
	ref := goldendata.Open(t, "qwen4_real.safetensors")
	ids, _ := golden.Ints(t, ref, "input_ids")
	if len(ids) < llm.PromptBF16Tokens {
		t.Fatalf("the prompt is %d tokens, too few to run in bf16", len(ids))
	}
	m, err := Load(golden.BF16(t), dir, Qwen4_35B_A3B, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	logits, err := m.append(ids, true)
	if err != nil {
		t.Fatal(err)
	}
	want := golden.Read(t, ref, "logits").Rows()
	var worst float64
	for i, w := range want {
		got := logits.V[i*logits.Shape[1] : (i+1)*logits.Shape[1]]
		maxErr, maxAbs := w.Errors(got)
		worst = max(worst, maxErr/maxAbs)
		golden.CompareRow(t, fmt.Sprintf("token %d", i), got, w, 0.5)
		// The sample of each row has its largest values.
		top := slices.Sorted(slices.Values(w.V))
		wantTop := w.Flat(argmaxF32(w.V))
		if margin := top[len(top)-1] - top[len(top)-2]; margin > float32(2*maxErr) && argmaxF32(got) != wantTop {
			t.Errorf("token %d: most likely next token %d, transformers' %d by a margin of %.2f", i, argmaxF32(got), wantTop, margin)
		}
	}
	t.Logf("%d tokens: worst relative error %.1e", len(ids), worst)
}

// BenchmarkRealDecode times Qwen4-35B-A3B-FP8 decoding one token at a time,
// after a short prompt, on the GPU.
func BenchmarkRealDecode(b *testing.B) {
	dir := os.Getenv("ML_QWEN4_DIR")
	if dir == "" {
		var err error
		if dir, err = hfhub.Snapshot("Qwen/Qwen4-35B-A3B-FP8"); err != nil {
			b.Skip(err)
		}
	}
	acc := newGPU(b)
	m, err := Load(acc, dir, Qwen4_35B_A3B, Options{})
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int, 32)
	for i := range prompt {
		prompt[i] = 1000 + 37*i
	}
	start := time.Now()
	logits, err := m.Append(prompt)
	if err != nil {
		b.Fatal(err)
	}
	b.Logf("prompt of %d tokens in %v", len(prompt), time.Since(start))
	uploads, hits := m.experts.Uploads, m.experts.Hits
	b.ResetTimer()
	for b.Loop() {
		if logits, err = m.Append([]int{argmaxF32(logits)}); err != nil {
			b.Fatal(err)
		}
	}
	b.Logf("experts while decoding: %d uploads, %d hits", m.experts.Uploads-uploads, m.experts.Hits-hits)
}

func argmaxF32(xs []float32) int {
	best := 0
	for i, x := range xs {
		if x > xs[best] {
			best = i
		}
	}
	return best
}
