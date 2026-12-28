package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
)

func randValue(r *rand.Rand, shape ...int) *Value {
	a := array.MakeAF32(shape...)
	for i := range a.V {
		a.V[i] = r.Float32()*2 - 1
	}
	return Concrete(a)
}

// TestConvTranspose2D checks ConvTranspose2D against its definition, a
// scatter of each input pixel times the kernel, run twice through an Inferrer
// so that its output tensor holds stale values the second time.
func TestConvTranspose2D(t *testing.T) {
	const N, cin, cout = 2, 5, 3
	cases := []struct {
		h, w, kh, kw     int
		p                conv.Params
		outPadH, outPadW int
		wantH, wantW     int
	}{
		// 1D upsampling along H by 10, 6 and 2, as in Kokoro.
		{7, 1, 20, 1, conv.Params{StrideH: 10, StrideW: 1, PadH: 5}, 0, 0, 70, 1},
		{7, 1, 12, 1, conv.Params{StrideH: 6, StrideW: 1, PadH: 3}, 0, 0, 42, 1},
		{7, 1, 3, 1, conv.Params{StrideH: 2, StrideW: 1, PadH: 1}, 1, 0, 14, 1},
		{3, 4, 3, 2, conv.Params{StrideH: 1, StrideW: 3, PadH: 1}, 0, 2, 3, 13},
	}
	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			t.Run(fmt.Sprintf("%s/%+v", accName, c), func(t *testing.T) {
				r := rand.New(rand.NewSource(5))
				x, w, b := randValue(r, N, c.h, c.w, cin), randValue(r, cin, c.kh, c.kw, cout), randValue(r, cout)
				y := ConvTranspose2D(x, w, b, c.p, c.outPadH, c.outPadW)
				if want := []int{N, c.wantH, c.wantW, cout}; !slices.Equal(y.Shape, want) {
					t.Fatalf("shape %v, want %v", y.Shape, want)
				}
				want := make([]float64, N*c.wantH*c.wantW*cout)
				for i := range want {
					want[i] = float64(b.Init.V[i%cout])
				}
				for n := range N {
					for ih := range c.h {
						for iw := range c.w {
							for kh := range c.kh {
								for kw := range c.kw {
									oh, ow := ih*c.p.StrideH-c.p.PadH+kh, iw*c.p.StrideW-c.p.PadW+kw
									if oh < 0 || ow < 0 || oh >= c.wantH || ow >= c.wantW {
										continue
									}
									for i := range cin {
										xv := float64(x.Init.V[((n*c.h+ih)*c.w+iw)*cin+i])
										for o := range cout {
											want[((n*c.wantH+oh)*c.wantW+ow)*cout+o] += xv * float64(w.Init.V[((i*c.kh+kh)*c.kw+kw)*cout+o])
										}
									}
								}
							}
						}
					}
				}
				in := NewInferrer(acc)
				defer in.Close()
				defer Free([]*Value{y})
				for pass := range 2 {
					if err := in.Infer([]*Value{y}); err != nil {
						t.Fatal(err)
					}
					for i, g := range get(t, y).V {
						if math.Abs(float64(g)-want[i]) > 1e-5 {
							t.Fatalf("pass %d: y[%d] = %v, want %v", pass, i, g, want[i])
						}
					}
				}
			})
		}
	}
}

// TestLSTM checks LSTM against PyTorch's equations for torch.nn.LSTM, in both
// directions.  (toolbox's test covers the recurrence more widely.)
func TestLSTM(t *testing.T) {
	const T, I, H = 6, 4, 3
	sigmoid := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(6))
			x := randValue(r, 1, T, I)
			var dirs []*Value
			want := make([]float64, T*2*H)
			for d := range 2 {
				wih, whh, b := randValue(r, 4*H, I), randValue(r, 4*H, H), randValue(r, 4*H)
				dirs = append(dirs, LSTM(x, wih, whh, b, d == 1))
				h, c := make([]float64, H), make([]float64, H)
				for s := range T {
					st := s
					if d == 1 {
						st = T - 1 - s
					}
					// W_i* is the first H rows of the weights, then W_f*,
					// W_g* and W_o*.
					gate := func(g, j int) float64 {
						row := g*H + j
						v := float64(b.Init.V[row])
						for i := range I {
							v += float64(wih.Init.V[row*I+i]) * float64(x.Init.V[st*I+i])
						}
						for i := range H {
							v += float64(whh.Init.V[row*H+i]) * h[i]
						}
						return v
					}
					next := make([]float64, H)
					for j := range H {
						c[j] = sigmoid(gate(1, j))*c[j] + sigmoid(gate(0, j))*math.Tanh(gate(2, j))
						next[j] = sigmoid(gate(3, j)) * math.Tanh(c[j])
						want[(st*2+d)*H+j] = next[j]
					}
					h = next
				}
			}
			y := Concat(2, dirs...)
			defer Free([]*Value{y})
			if err := Infer(acc, []*Value{y}); err != nil {
				t.Fatal(err)
			}
			for i, g := range get(t, y).V {
				if math.Abs(float64(g)-want[i]) > 1e-5 {
					t.Fatalf("y[%d] = %v, want %v", i, g, want[i])
				}
			}
		})
	}
}

func TestLSTMHasNoGradient(t *testing.T) {
	acc := testAccelerators(t)["simd"]
	r := rand.New(rand.NewSource(1))
	x := randValue(r, 2, 3)
	x.RequiresGrad = true
	y := LSTM(x, randValue(r, 8, 3), randValue(r, 8, 2), nil, false)
	if err := ForwardEvaluate(acc, []*Value{y}); err != nil {
		t.Fatal(err)
	}
	if err := Backpropagate(acc, []*Value{y}); err == nil || !strings.Contains(err.Error(), "no gradient") {
		t.Errorf("Backpropagate gave error %v, want no gradient", err)
	}
}
