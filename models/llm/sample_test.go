package llm

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestTop(t *testing.T) {
	logits := []float32{1, 5, 3, float32(math.NaN()), 5, -2, 4}
	for k, want := range map[int][]int{
		1: {1}, 3: {1, 4, 6}, 0: {1, 4, 6, 2, 0, 5}, 6: {1, 4, 6, 2, 0, 5}, 7: {1, 4, 6, 2, 0, 5},
	} {
		if got := top(logits, k); !slices.Equal(got, want) {
			t.Errorf("top(%d) = %v, want %v", k, got, want)
		}
	}
}

func TestSample(t *testing.T) {
	// Probabilities 4/8, 2/8, 1/8, 1/8 at temperature 1.
	ln2 := float32(math.Ln2)
	logits := []float32{2 * ln2, ln2, 0, 0}
	freq := func(s Sampler) []float64 {
		s.Rand = rand.New(rand.NewPCG(1, 2))
		const n = 100000
		f := make([]float64, len(logits))
		for range n {
			f[s.Sample(logits)] += 1.0 / n
		}
		return f
	}
	for _, c := range []struct {
		name string
		s    Sampler
		want []float64
	}{
		{"greedy", Sampler{}, []float64{1, 0, 0, 0}},
		{"top-k 1", Sampler{Temperature: 1, TopK: 1}, []float64{1, 0, 0, 0}},
		{"temperature 1", Sampler{Temperature: 1}, []float64{0.5, 0.25, 0.125, 0.125}},
		{"temperature 0.5", Sampler{Temperature: 0.5}, []float64{16. / 22, 4. / 22, 1. / 22, 1. / 22}},
		{"top-k 2", Sampler{Temperature: 1, TopK: 2}, []float64{2. / 3, 1. / 3, 0, 0}},
		{"top-p 0.7", Sampler{Temperature: 1, TopP: 0.7}, []float64{2. / 3, 1. / 3, 0, 0}},
		{"top-p 0.75", Sampler{Temperature: 1, TopP: 0.75}, []float64{2. / 3, 1. / 3, 0, 0}},
		{"top-p 0.4", Sampler{Temperature: 1, TopP: 0.4}, []float64{1, 0, 0, 0}},
	} {
		got := freq(c.s)
		for i := range got {
			if math.Abs(got[i]-c.want[i]) > 0.01 {
				t.Errorf("%s: frequencies %.3f, want %.3f", c.name, got, c.want)
				break
			}
		}
	}
}

func BenchmarkSample(b *testing.B) {
	r := rand.New(rand.NewPCG(1, 2))
	logits := make([]float32, 151936)
	for i := range logits {
		logits[i] = float32(r.NormFloat64() * 3)
	}
	s := Sampler{Temperature: 0.7, TopK: 20, TopP: 0.8, Rand: r}
	for range b.N {
		s.Sample(logits)
	}
}

func TestRepeatPenalty(t *testing.T) {
	logits := []float32{2, 1.9, -1, -1.05}
	s := Sampler{RepeatPenalty: 1.1}
	if got := s.SampleAfter(logits, []int{0, 0, 2}); got != 1 {
		t.Errorf("chose %d; 2/1.1 < 1.9", got)
	}
	if logits[0] != 2 || logits[2] != -1 {
		t.Errorf("logits changed: %v", logits)
	}
	s.RepeatLastN = 1
	if got := s.SampleAfter(logits, []int{0, 1}); got != 0 {
		t.Errorf("chose %d; only token 1 is penalized", got)
	}
	logits = []float32{-1, -1.05}
	s.RepeatLastN = 0
	if got := s.SampleAfter(logits, []int{0}); got != 1 {
		t.Errorf("chose %d; -1×1.1 < -1.05", got)
	}
}
