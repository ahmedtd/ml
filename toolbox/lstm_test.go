package toolbox

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// lstmReference is LSTM in float64.
func lstmReference(z, w *array.AF32, n, T, H int, reverse bool) []float64 {
	sigmoid := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	y := make([]float64, n*T*H)
	for seq := range n {
		h, c := make([]float64, H), make([]float64, H)
		for s := range T {
			t := s
			if reverse {
				t = T - 1 - s
			}
			gates := make([]float64, 4*H)
			for r := range gates {
				gates[r] = float64(z.V[(seq*T+t)*4*H+r])
				for i := range H {
					gates[r] += float64(w.V[r*H+i]) * h[i]
				}
			}
			for j := range H {
				c[j] = sigmoid(gates[H+j])*c[j] + sigmoid(gates[j])*math.Tanh(gates[2*H+j])
				h[j] = sigmoid(gates[3*H+j]) * math.Tanh(c[j])
				y[(seq*T+t)*H+j] = h[j]
			}
		}
	}
	return y
}

func TestLSTM(t *testing.T) {
	cases := []struct {
		batch []int
		T, H  int
	}{
		{nil, 1, 1},
		{nil, 9, 5},
		{[]int{1}, 60, 256}, // Kokoro's hidden size
		{[]int{2, 3}, 7, 300},
		{[]int{2}, 3, tensor.MaxLSTMHidden},
		{[]int{4099}, 2, 3}, // more sequences than workgroups
	}
	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			for _, reverse := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%v/reverse=%v", accName, c, reverse), func(t *testing.T) {
					r := rand.New(rand.NewSource(3))
					z := randAF32(r, append(append([]int{}, c.batch...), c.T, 4*c.H)...)
					for i := range z.V {
						z.V[i] *= 3
					}
					w := randAF32(r, 4*c.H, c.H)
					for i := range w.V {
						w.V[i] *= float32(1 / math.Sqrt(float64(c.H)))
					}
					want := lstmReference(z, w, tensor.Size(c.batch), c.T, c.H, reverse)
					// Stale contents are overwritten.
					y := up(t, acc, filled(42, append(append([]int{}, c.batch...), c.T, c.H)...))
					if err := acc.LSTM(up(t, acc, z), up(t, acc, w), y, reverse); err != nil {
						t.Fatalf("LSTM: %v", err)
					}
					checkRel(t, "y", down(t, acc, y), want, 1e-5)
				})
			}
		}
		t.Run(accName+"/errors", func(t *testing.T) {
			z, w, y := alloc(t, acc, 5, 12), alloc(t, acc, 12, 3), alloc(t, acc, 5, 3)
			wantErr(t, "w", acc.LSTM(z, alloc(t, acc, 9, 3), y, false), "w has shape")
			wantErr(t, "z", acc.LSTM(alloc(t, acc, 5, 9), w, y, false), "z has shape")
			wantErr(t, "y", acc.LSTM(z, w, alloc(t, acc, 5, 4), false), "y has shape")
			big := tensor.MaxLSTMHidden + 1
			wantErr(t, "H", acc.LSTM(z, alloc(t, acc, 4*big, big), y, false), "more than")
		})
	}
}
