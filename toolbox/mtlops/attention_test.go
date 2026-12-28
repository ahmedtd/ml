//go:build darwin && arm64

package mtlops

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestAttentionChunks checks Attention against the CPU's in both precisions,
// with the queries in one chunk or several.
func TestAttentionChunks(t *testing.T) {
	defer func(n int) { maxScores = n }(maxScores)
	for _, bf16 := range []bool{false, true} {
		for _, c := range [][4]int{{3, 200, 200, 32}, {2, 64, 33, 16}, {2, 130, 301, 17}, {1, 17, 1, 5}} {
			for _, scores := range []int{1, 2 * 301 * 128, 1 << 25} {
				t.Run(fmt.Sprintf("bf16=%v %v %d", bf16, c, scores), func(t *testing.T) {
					acc := newTestAccelerator(t)
					if bf16 {
						acc = newBF16Accelerator(t)
					}
					maxScores = scores
					H, Tq, Tk, D := c[0], c[1], c[2], c[3]
					r := rand.New(rand.NewPCG(5, 6))
					q, k, v := randomArray(r, H, Tq, D), randomArray(r, H, Tk, D), randomArray(r, H, Tk, D)
					scale := float32(1 / math.Sqrt(float64(D)))
					want, got := array.MakeAF32(H, Tq, D), array.MakeAF32(H, Tq, D)
					cpu := simdops.Accelerator{}
					ts := make([]tensor.Tensor, 4)
					for i, a := range []*array.AF32{q, k, v, want} {
						var err error
						if ts[i], err = cpu.Alloc(a.Shape...); err != nil {
							t.Fatal(err)
						}
						if err := cpu.Upload(ts[i], a); err != nil {
							t.Fatal(err)
						}
					}
					if err := cpu.Attention(ts[0], ts[1], ts[2], ts[3], scale); err != nil {
						t.Fatal(err)
					}
					if err := cpu.Download(want, ts[3]); err != nil {
						t.Fatal(err)
					}
					y := upload(t, acc, got)
					if err := acc.Attention(upload(t, acc, q), upload(t, acc, k), upload(t, acc, v), y, scale); err != nil {
						t.Fatal(err)
					}
					if err := acc.Download(got, y); err != nil {
						t.Fatal(err)
					}
					tol := 1e-5
					if bf16 {
						tol = 2e-2 // the values are about 1, and rounded by up to 2^-8
					}
					worst := 0.0
					for i := range want.V {
						worst = max(worst, math.Abs(float64(got.V[i]-want.V[i])))
					}
					if !(worst <= tol) {
						t.Errorf("largest error is %.2g, want at most %.2g", worst, tol)
					}
				})
			}
		}
	}
}

func BenchmarkAttention(b *testing.B) {
	defer func(n int) { maxScores = n }(maxScores)
	const H, T, D = 24, 4352, 128 // Flux at 1024x1024
	for _, bits := range []int{23, 24, 25, 26} {
		b.Run(fmt.Sprintf("maxScores=2^%d", bits), func(b *testing.B) {
			acc := newBF16Accelerator(b)
			maxScores = 1 << bits
			q, k, v, y := upload(b, acc, array.MakeAF32(H, T, D)), upload(b, acc, array.MakeAF32(H, T, D)), upload(b, acc, array.MakeAF32(H, T, D)), upload(b, acc, array.MakeAF32(H, T, D))
			benchmarkProduct(b, acc, 4*H*T*T*D, func() error { return acc.Attention(q, k, v, y, 0.1) })
		})
	}
}
