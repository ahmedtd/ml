package wgpuops

import (
	"math/rand/v2"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

func randomArray(r *rand.Rand, shape ...int) *array.AF32 {
	a := array.MakeAF32(shape...)
	for i := range a.V {
		a.V[i] = float32(r.NormFloat64())
	}
	return a
}

func upload(t testing.TB, acc *Accelerator, a *array.AF32) tensor.Tensor {
	t.Helper()
	x, err := acc.Alloc(a.Shape...)
	if err != nil {
		t.Fatal(err)
	}
	if err := acc.Upload(x, a); err != nil {
		t.Fatal(err)
	}
	return x
}

// benchmarkProduct times f, which records a product of the given number of
// floating-point operations.
func benchmarkProduct(b *testing.B, acc *Accelerator, flop float64, f func() error) {
	if err := f(); err != nil {
		b.Fatal(err)
	}
	if err := acc.sync(); err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if err := f(); err != nil {
			b.Fatal(err)
		}
		// Waiting for each one costs little next to the product itself.
		if err := acc.sync(); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(flop*float64(b.N)/b.Elapsed().Seconds()/1e12, "TFLOPS")
}
