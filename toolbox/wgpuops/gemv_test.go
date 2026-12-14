package wgpuops

import (
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// BenchmarkGemv times Dense with one row of x, as a language model's step
// is, for each format of w, reporting the rate at which it reads w.  It
// cycles through copies of w, as a model does through its layers, so that
// they don't stay in the GPU's cache (64 MiB on an RTX 5080).
func BenchmarkGemv(b *testing.B) {
	const I, O = 3840, 15360 // Gemma 4 12B's MLP
	const reps = 50          // products between waits, each of a copy of w
	for _, dtype := range []tensor.DType{tensor.F32, tensor.BF16, tensor.F8E4M3, tensor.Q8_0, tensor.Q6_K, tensor.Q4_K} {
		b.Run(dtype.String(), func(b *testing.B) {
			acc := newTestAccelerator(b)
			x, bias, y := upload(b, acc, array.MakeAF32(1, I)), upload(b, acc, array.MakeAF32(O)), upload(b, acc, array.MakeAF32(1, O))
			bytes := O * I * 4
			switch {
			case dtype.Is16():
				bytes = O * I * 2
			case dtype == tensor.F8E4M3:
				bytes = O * I
			case dtype.IsQuant():
				bytes, _ = dtype.QuantBytes([]int{O, I})
			}
			ws := make([]tensor.Tensor, max(2, (1<<29)/bytes))
			for i := range ws {
				var err error
				switch {
				case dtype == tensor.F32:
					ws[i], err = acc.Alloc(O, I)
				case dtype.Is16():
					ws[i], err = acc.Alloc16(dtype, O, I)
				case dtype == tensor.F8E4M3:
					ws[i], err = acc.Alloc8(O, I)
				default:
					ws[i], err = acc.AllocQuant(dtype, O, I)
				}
				if err != nil {
					b.Fatal(err)
				}
			}
			for b.Loop() {
				for i := range reps {
					if err := acc.Dense(ws[i%len(ws)], x, bias, y); err != nil {
						b.Fatal(err)
					}
				}
				if err := acc.sync(); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(bytes*reps*b.N)/b.Elapsed().Seconds()/1e9, "GB/s")
			b.ReportMetric(b.Elapsed().Seconds()/float64(reps*b.N)*1e6, "µs/product")
		})
	}
}

// BenchmarkDensePrefill times Dense with a chunk of a prompt, as a language
// model's prefill runs it, with the WGSL kernels, for each format of w.
func BenchmarkDensePrefill(b *testing.B) {
	const T, I, O = 256, 3840, 15360
	for _, dtype := range []tensor.DType{tensor.F32, tensor.BF16, tensor.F16, tensor.F8E4M3, tensor.Q8_0, tensor.Q6_K, tensor.Q4_K} {
		b.Run(dtype.String(), func(b *testing.B) {
			acc := newTestAccelerator(b)
			acc.SetBF16(false)
			x, bias, y := upload(b, acc, array.MakeAF32(T, I)), upload(b, acc, array.MakeAF32(O)), upload(b, acc, array.MakeAF32(T, O))
			var w tensor.Tensor
			var err error
			switch {
			case dtype == tensor.F32:
				w, err = acc.Alloc(O, I)
			case dtype.Is16():
				w, err = acc.Alloc16(dtype, O, I)
			case dtype == tensor.F8E4M3:
				w, err = acc.Alloc8(O, I)
			default:
				w, err = acc.AllocQuant(dtype, O, I)
			}
			if err != nil {
				b.Fatal(err)
			}
			benchmarkProduct(b, acc, 2*T*I*O, func() error { return acc.Dense(w, x, bias, y) })
		})
	}
}
