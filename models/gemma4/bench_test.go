package gemma4

import (
	"fmt"
	"math/rand/v2"
	"testing"
	"time"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// BenchmarkDecode times a step of generation, a token after a context of
// each size, with the 12B model.  It reports the time to run the context
// too, as prompt-tok/s.
func BenchmarkDecode(b *testing.B) {
	dir, err := DefaultDir()
	if err != nil {
		b.Skip(err)
	}
	benchmarkDecode(b, func(acc toolbox.Accelerator) (*Model, error) { return Load(acc, dir, Options{}) })
}

// BenchmarkDecodeGGUF is BenchmarkDecode for the GGUF file of ggufPath.
func BenchmarkDecodeGGUF(b *testing.B) {
	path := ggufPath(b)
	benchmarkDecode(b, func(acc toolbox.Accelerator) (*Model, error) { return LoadGGUF(acc, path, Options{}) })
}

func benchmarkDecode(b *testing.B, load func(toolbox.Accelerator) (*Model, error)) {
	accs := golden.Accelerators(b)
	for _, name := range []string{"metal", "wgpu"} {
		if acc, ok := accs[name]; ok {
			b.Run(name, func(b *testing.B) { benchmarkDecodeOn(b, acc, load) })
		}
	}
}

func benchmarkDecodeOn(b *testing.B, acc toolbox.Accelerator, load func(toolbox.Accelerator) (*Model, error)) {
	start := time.Now()
	m, err := load(acc)
	if err != nil {
		b.Fatal(err)
	}
	b.Logf("loaded in %v", time.Since(start))
	defer m.Close()
	r := rand.New(rand.NewPCG(1, 2))
	tokens := func(n int) []int {
		ts := make([]int, n)
		for i := range ts {
			ts[i] = r.IntN(m.Config.VocabSize)
		}
		return ts
	}
	// Away from the global caches' sizes (powers of 2), so that they don't
	// grow.
	for _, n := range []int{16, 900, 3800} {
		b.Run(fmt.Sprintf("context=%d", n), func(b *testing.B) {
			m.Truncate(0)
			start := time.Now()
			if _, err := m.Append(tokens(n)); err != nil {
				b.Fatal(err)
			}
			prompt := time.Since(start)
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
			b.ReportMetric(float64(n)/prompt.Seconds(), "prompt-tok/s")
		})
	}
}
