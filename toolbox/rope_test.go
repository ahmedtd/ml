package toolbox

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
)

func TestRope(t *testing.T) {
	shapes := [][]int{
		{5, 2, 4},       // (T, H, D)
		{2, 3, 4, 6},    // a batch dimension
		{2, 2, 7, 3, 2}, // two batch dimensions, D = 2
		{9, 24, 128},    // Flux's heads
	}
	for accName, acc := range testAccelerators(t) {
		for _, shape := range shapes {
			for _, mode := range []struct{ inverse, accumulate bool }{{false, false}, {true, false}, {false, true}, {true, true}} {
				name := fmt.Sprintf("%s/%v_inv%v_acc%v", accName, shape, mode.inverse, mode.accumulate)
				t.Run(name, func(t *testing.T) {
					r := rand.New(rand.NewSource(6))
					rank := len(shape)
					T, H, D := shape[rank-3], shape[rank-2], shape[rank-1]
					x := randAF32(r, shape...)
					// Angles over several turns, as at Flux's larger positions.
					cos, sin := array.MakeAF32(T, D/2), array.MakeAF32(T, D/2)
					theta := make([]float64, T*D/2)
					for i := range theta {
						theta[i] = (r.Float64()*2 - 1) * 20
						cos.V[i], sin.V[i] = float32(math.Cos(theta[i])), float32(math.Sin(theta[i]))
					}
					prior := randAF32(r, shape...)
					want := make([]float64, len(x.V))
					if mode.accumulate {
						want, _ = startFrom(prior)
					}
					for p := range len(x.V) / 2 {
						j := p % (D / 2)
						tt := p / (D / 2) / H % T
						c, s := float64(cos.V[tt*D/2+j]), float64(sin.V[tt*D/2+j])
						if mode.inverse {
							s = -s
						}
						x0, x1 := float64(x.V[2*p]), float64(x.V[2*p+1])
						want[2*p] += c*x0 - s*x1
						want[2*p+1] += s*x0 + c*x1
					}
					y := up(t, acc, prior)
					if err := acc.Rope(up(t, acc, x), up(t, acc, cos), up(t, acc, sin), y, mode.inverse, mode.accumulate); err != nil {
						t.Fatalf("Rope: %v", err)
					}
					checkRel(t, "y", down(t, acc, y), want, 1e-5)
				})
			}
		}
		t.Run(accName+"/errors", func(t *testing.T) {
			x, cs := alloc(t, acc, 3, 2, 4), alloc(t, acc, 3, 2)
			wantErr(t, "rank", acc.Rope(alloc(t, acc, 3, 4), alloc(t, acc, 3, 2), alloc(t, acc, 3, 2), alloc(t, acc, 3, 4), false, false), "want (batch..., T, H, D)")
			wantErr(t, "odd D", acc.Rope(alloc(t, acc, 3, 2, 3), cs, cs, alloc(t, acc, 3, 2, 3), false, false), "D even")
			wantErr(t, "bad cos", acc.Rope(x, alloc(t, acc, 3, 4), cs, alloc(t, acc, 3, 2, 4), false, false), "cos")
			wantErr(t, "bad y", acc.Rope(x, cs, cs, alloc(t, acc, 3, 2, 2), false, false), "y")
		})
	}
}
