package qwen4

import (
	"os"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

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
// in fp32, from python/gen_qwen4_golden.py real: each layer's output, the
// final mixer's, and the logits of every token of the prompt; and then the
// logits of its last tokens run one at a time. (Both track transformers in
// float64 to about 1e-5; python/gen_qwen4_golden.py real --float64 writes
// that.)
func TestRealMatchesTransformers(t *testing.T) {
	if testing.Short() {
		t.Skip("loads a 35B model")
	}
	dir := realDir(t)
	ref := golden.OpenGolden(t, "qwen4_real.safetensors", "real (python/gen_qwen4_golden.py)")
	ids, _ := golden.Ints(t, ref, "input_ids")
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	defer acc.Close()
	m, err := Load(acc, dir, Qwen4_35B_A3B, Options{})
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

	want, err := ref.ReadAF32("logits")
	if err != nil {
		t.Fatal(err)
	}
	V := Qwen4_35B_A3B.VocabSize
	m.Truncate(len(ids) - 4)
	for end := len(ids) - 3; end <= len(ids); end++ {
		got, err := m.Append(ids[end-1 : end])
		if err != nil {
			t.Fatal(err)
		}
		compare(t, "one at a time", got, want.V[(end-1)*V:end*V], 1e-4)
	}
	t.Logf("experts: %d uploads, %d hits", m.experts.Uploads, m.experts.Hits)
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
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		b.Skip(err)
	}
	defer acc.Close()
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
