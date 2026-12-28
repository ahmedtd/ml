package simdops

import (
	"math"
	"runtime"
	"sync"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// LSTM computes an LSTM layer's recurrence.  See toolbox.Accelerator.  The
// sequences are independent, so they run in parallel.
func (Accelerator) LSTM(z, w, y tensor.Tensor, reverse bool) error {
	hs, err := hosts([]string{"z", "w", "y"}, z, w, y)
	if err != nil {
		return err
	}
	if err := checkDistinct("y", hs[2], hs[:2]...); err != nil {
		return err
	}
	n, T, H, err := tensor.CheckLSTM(z.Shape(), w.Shape(), y.Shape())
	if err != nil {
		return err
	}
	zv, wv, yv := hs[0].V, hs[1].V, hs[2].V
	workers := min(n, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for k := range workers {
		wg.Go(func() {
			for seq := k; seq < n; seq += workers {
				lstm(zv[seq*T*4*H:][:T*4*H], wv, yv[seq*T*H:][:T*H], T, H, reverse)
			}
		})
	}
	wg.Wait()
	return nil
}

// lstm is LSTM for one sequence.
func lstm(z, w, y []float32, T, H int, reverse bool) {
	h := make([]float32, H) // the last step's output
	c := make([]float32, H)
	for s := range T {
		t := s
		if reverse {
			t = T - 1 - s
		}
		zt, yt := z[t*4*H:][:4*H], y[t*H:][:H]
		gate := func(g, j int) float64 {
			r := g*H + j
			return float64(zt[r] + denseDot2SIMD(w[r*H:][:H], h))
		}
		for j := range yt {
			i, f, g, o := gate(0, j), gate(1, j), gate(2, j), gate(3, j)
			cj := sigmoid(f)*float64(c[j]) + sigmoid(i)*math.Tanh(g)
			c[j] = float32(cj)
			yt[j] = float32(sigmoid(o) * math.Tanh(cj))
		}
		h = yt
	}
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
