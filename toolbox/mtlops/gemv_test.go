//go:build darwin && arm64

package mtlops

import (
	"testing"
	"time"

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
// model's prefill runs it, without the tensor ops, for each format of w.
func BenchmarkDensePrefill(b *testing.B) {
	const T, I, O = 256, 3840, 15360
	for _, dtype := range []tensor.DType{tensor.F32, tensor.BF16, tensor.F16, tensor.F8E4M3, tensor.Q8_0, tensor.Q6_K, tensor.Q4_K} {
		b.Run(dtype.String(), func(b *testing.B) {
			acc := newTestAccelerator(b)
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

// BenchmarkGemvToken times the matrix-vector products of a step of Gemma 4
// 12B, from a GGUF file quantized to Q4_K_M, with the shapes and formats of
// its weights.  It reports the time per token, and the rate at which the
// products read the weights.
func BenchmarkGemvToken(b *testing.B) {
	type shape struct {
		n     int // how many in a step
		dtype tensor.DType
		O, I  int
	}
	shapes := []shape{
		{96, tensor.Q4_K, 15360, 3840}, // ffn_gate, ffn_up
		{24, tensor.Q4_K, 3840, 15360}, // ffn_down
		{24, tensor.Q6_K, 3840, 15360}, // ffn_down
		{40, tensor.Q4_K, 4096, 3840},  // attn_q
		{8, tensor.Q4_K, 8192, 3840},   // attn_q, global
		{60, tensor.Q4_K, 2048, 3840},  // attn_k, attn_v
		{20, tensor.Q6_K, 2048, 3840},  // attn_v
		{8, tensor.Q4_K, 512, 3840},    // attn_k, global
		{40, tensor.Q4_K, 3840, 4096},  // attn_output
		{1, tensor.Q6_K, 262144, 3840}, // token_embd, as the output
	}
	acc := newTestAccelerator(b)
	var total time.Duration
	var bytes int
	for _, s := range shapes {
		x, bias, y := upload(b, acc, array.MakeAF32(1, s.I)), upload(b, acc, array.MakeAF32(s.O)), upload(b, acc, array.MakeAF32(1, s.O))
		size, _ := s.dtype.QuantBytes([]int{s.O, s.I})
		// Enough copies not to stay in the cache, as in a model.
		ws := make([]tensor.Tensor, max(2, min(s.n, (1<<29)/size)))
		for i := range ws {
			var err error
			if ws[i], err = acc.AllocQuant(s.dtype, s.O, s.I); err != nil {
				b.Fatal(err)
			}
		}
		const reps = 20
		run := func() time.Duration {
			start := time.Now()
			for i := range reps {
				if err := acc.Dense(ws[i%len(ws)], x, bias, y); err != nil {
					b.Fatal(err)
				}
			}
			if err := acc.sync(); err != nil {
				b.Fatal(err)
			}
			return time.Since(start) / reps
		}
		run()
		d := run()
		for range 2 {
			d = min(d, run())
		}
		b.Logf("%2d x %v [%d %d]: %v each, %.0f GB/s", s.n, s.dtype, s.O, s.I, d, float64(size)/d.Seconds()/1e9)
		total += time.Duration(s.n) * d
		bytes += s.n * size
		for _, w := range ws {
			acc.Free(w)
		}
		for _, t := range []tensor.Tensor{x, bias, y} {
			acc.Free(t)
		}
	}
	for b.Loop() {
	}
	b.ReportMetric(float64(total.Microseconds())/1000, "ms/token")
	b.ReportMetric(float64(bytes)/total.Seconds()/1e9, "GB/s")
}
