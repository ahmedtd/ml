package toolbox

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/array"
	"math"
	"math/rand"
	"testing"
)

func TestGatedDeltaRule(t *testing.T) {
	shapes := []struct{ T, Hk, Hv, Dk, Dv int }{
		{1, 1, 1, 4, 4},
		{7, 2, 4, 8, 16},     // value heads sharing key heads
		{5, 1, 3, 3, 70},     // Dv not a multiple of a workgroup's columns
		{40, 2, 4, 128, 128}, // Qwen3.5's head sizes
	}
	for accName, acc := range testAccelerators(t) {
		for _, s := range shapes {
			t.Run(fmt.Sprintf("%s/%v", accName, s), func(t *testing.T) {
				r := rand.New(rand.NewSource(7))
				q, k := randAF32(r, s.T, s.Hk, s.Dk), randAF32(r, s.T, s.Hk, s.Dk)
				v := randAF32(r, s.T, s.Hv, s.Dv)
				g, beta := randAF32(r, s.T, s.Hv), randAF32(r, s.T, s.Hv)
				// Unit keys keep the state bounded, as in Qwen3.5, which
				// normalizes them: the update is then a contraction.
				for i := 0; i < len(k.V); i += s.Dk {
					var n float64
					for _, x := range k.V[i : i+s.Dk] {
						n += float64(x) * float64(x)
					}
					for j := range s.Dk {
						k.V[i+j] /= float32(math.Sqrt(n))
					}
				}
				for i := range g.V {
					g.V[i] = -float32(math.Abs(float64(g.V[i])))
					beta.V[i] = (beta.V[i] + 1) / 2
				}

				// The recurrence, in float64.
				want := make([]float64, len(v.V))
				wantS := make([]float64, s.Hv*s.Dk*s.Dv) // the final states
				for h := range s.Hv {
					kh := h / (s.Hv / s.Hk)
					S := wantS[h*s.Dk*s.Dv:][:s.Dk*s.Dv]
					for tt := range s.T {
						qt, kt := q.V[(tt*s.Hk+kh)*s.Dk:][:s.Dk], k.V[(tt*s.Hk+kh)*s.Dk:][:s.Dk]
						decay, b := math.Exp(float64(g.V[tt*s.Hv+h])), float64(beta.V[tt*s.Hv+h])
						for i := range S {
							S[i] *= decay
						}
						for j := range s.Dv {
							var mem float64
							for i := range s.Dk {
								mem += S[i*s.Dv+j] * float64(kt[i])
							}
							delta := b * (float64(v.V[(tt*s.Hv+h)*s.Dv+j]) - mem)
							var out float64
							for i := range s.Dk {
								S[i*s.Dv+j] += float64(kt[i]) * delta
								out += S[i*s.Dv+j] * float64(qt[i])
							}
							want[(tt*s.Hv+h)*s.Dv+j] = out
						}
					}
				}

				y := alloc(t, acc, s.T, s.Hv, s.Dv)
				if err := acc.GatedDeltaRule(up(t, acc, q), up(t, acc, k), up(t, acc, v), up(t, acc, g), up(t, acc, beta), nil, y); err != nil {
					t.Fatalf("GatedDeltaRule: %v", err)
				}
				checkRel(t, "y", down(t, acc, y), want, 1e-5)

				// The same sequence in two parts, the second starting
				// from the states the first leaves.
				st := alloc(t, acc, s.Hv, s.Dk, s.Dv)
				first := s.T / 2
				var got []float32
				for _, part := range [][2]int{{0, first}, {first, s.T}} {
					n := part[1] - part[0]
					sl := func(a []float32, row int) *array.AF32 {
						return &array.AF32{V: a[part[0]*row : part[1]*row], Shape: nil}
					}
					qp, kp := sl(q.V, s.Hk*s.Dk), sl(k.V, s.Hk*s.Dk)
					qp.Shape, kp.Shape = []int{n, s.Hk, s.Dk}, []int{n, s.Hk, s.Dk}
					vp := sl(v.V, s.Hv*s.Dv)
					vp.Shape = []int{n, s.Hv, s.Dv}
					gp, bp := sl(g.V, s.Hv), sl(beta.V, s.Hv)
					gp.Shape, bp.Shape = []int{n, s.Hv}, []int{n, s.Hv}
					if n == 0 {
						continue
					}
					yp := alloc(t, acc, n, s.Hv, s.Dv)
					if err := acc.GatedDeltaRule(up(t, acc, qp), up(t, acc, kp), up(t, acc, vp), up(t, acc, gp), up(t, acc, bp), st, yp); err != nil {
						t.Fatalf("GatedDeltaRule with states: %v", err)
					}
					got = append(got, down(t, acc, yp).V...)
				}
				checkRel(t, "y in parts", &array.AF32{V: got, Shape: []int{s.T, s.Hv, s.Dv}}, want, 1e-5)
				checkRel(t, "final states", down(t, acc, st), wantS, 1e-5)
			})
		}
		t.Run(accName+"/errors", func(t *testing.T) {
			q, v, g := alloc(t, acc, 3, 2, 4), alloc(t, acc, 3, 4, 5), alloc(t, acc, 3, 4)
			wantErr(t, "heads", acc.GatedDeltaRule(alloc(t, acc, 3, 3, 4), alloc(t, acc, 3, 3, 4), v, g, g, nil, alloc(t, acc, 3, 4, 5)), "multiple of Hk")
			wantErr(t, "k", acc.GatedDeltaRule(q, alloc(t, acc, 3, 2, 5), v, g, g, nil, alloc(t, acc, 3, 4, 5)), "k has shape")
			wantErr(t, "g", acc.GatedDeltaRule(q, q, v, alloc(t, acc, 3, 2), g, nil, alloc(t, acc, 3, 4, 5)), "g has shape")
			wantErr(t, "y", acc.GatedDeltaRule(q, q, v, g, g, nil, alloc(t, acc, 3, 4, 4)), "y has shape")
			wantErr(t, "s", acc.GatedDeltaRule(q, q, v, g, g, alloc(t, acc, 4, 4, 4), alloc(t, acc, 3, 4, 5)), "s has shape")
			big := alloc(t, acc, 1, 1, 129)
			wantErr(t, "Dk", acc.GatedDeltaRule(big, big, alloc(t, acc, 1, 1, 2), alloc(t, acc, 1, 1), alloc(t, acc, 1, 1), nil, alloc(t, acc, 1, 1, 2)), "more than 128")
		})
	}
}
