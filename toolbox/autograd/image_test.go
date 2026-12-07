package autograd

import (
	"math"
	"math/rand"
	"testing"
)

// TestGroupNormMatchesReference checks GroupNorm against a direct float64
// computation of PyTorch's definition.
func TestGroupNormMatchesReference(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(7))
			const N, H, W, C, G = 2, 3, 4, 8, 4
			const eps = 1e-6
			x, w, b := randParam(r, N, H, W, C), randParam(r, C), randParam(r, C)
			y := GroupNorm(x, G, w, b, eps)
			roots := []*Value{y}
			defer Free(roots)
			if err := Infer(acc, roots); err != nil {
				t.Fatal(err)
			}
			got := get(t, y).V
			xv, wv, bv := x.Init.V, w.Init.V, b.Init.V
			cg := C / G
			for n := range N {
				for g := range G {
					var sum, sq float64
					idx := func(p, c int) int { return (n*H*W+p)*C + g*cg + c }
					for p := range H * W {
						for c := range cg {
							sum += float64(xv[idx(p, c)])
						}
					}
					mean := sum / float64(H*W*cg)
					for p := range H * W {
						for c := range cg {
							d := float64(xv[idx(p, c)]) - mean
							sq += d * d
						}
					}
					rstd := 1 / math.Sqrt(sq/float64(H*W*cg)+eps)
					for p := range H * W {
						for c := range cg {
							i, ch := idx(p, c), g*cg+c
							want := (float64(xv[i])-mean)*rstd*float64(wv[ch]) + float64(bv[ch])
							if math.Abs(float64(got[i])-want) > 1e-5 {
								t.Fatalf("y[%d] = %v, want %v", i, got[i], want)
							}
						}
					}
				}
			}
		})
	}
}

func TestUpsample2x(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(8))
			const N, H, W, C = 2, 3, 5, 2
			x := randParam(r, N, H, W, C)
			y := Upsample2x(x)
			roots := []*Value{y}
			defer Free(roots)
			if err := Infer(acc, roots); err != nil {
				t.Fatal(err)
			}
			got := get(t, y).V
			for n := range N {
				for i := range 2 * H {
					for j := range 2 * W {
						for c := range C {
							g := got[((n*2*H+i)*2*W+j)*C+c]
							want := x.Init.V[((n*H+i/2)*W+j/2)*C+c]
							if g != want {
								t.Fatalf("y[%d, %d, %d, %d] = %v, want %v", n, i, j, c, g, want)
							}
						}
					}
				}
			}
		})
	}
}
