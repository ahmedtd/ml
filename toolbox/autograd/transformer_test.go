package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

func randParam(r *rand.Rand, shape ...int) *Value {
	a := array.MakeAF32(shape...)
	for i := range a.V {
		a.V[i] = r.Float32()*2 - 1
	}
	return Parameter(a)
}

// checkGradients backpropagates the loss
//
//	J = sum_i c[i] * out[i]
//
// for random c, and compares the gradient of every value in params against
// central finite differences of J.
func checkGradients(t *testing.T, acc toolbox.Accelerator, out *Value, params map[string]*Value) {
	t.Helper()
	r := rand.New(rand.NewSource(99))
	roots := []*Value{out}
	c := make([]float32, tensor.Size(out.Shape))
	for i := range c {
		c[i] = r.Float32()*2 - 1
	}
	loss := func() float64 {
		if err := ForwardEvaluate(acc, roots); err != nil {
			t.Fatalf("ForwardEvaluate: %v", err)
		}
		var j float64
		for i, v := range get(t, out).V {
			j += float64(c[i]) * float64(v)
		}
		return j
	}

	loss()
	setGrad(t, acc, out, c)
	if err := Backpropagate(acc, roots); err != nil {
		t.Fatalf("Backpropagate: %v", err)
	}

	const eps = 1e-2
	for name, p := range params {
		got := grad(t, p).V
		vals := get(t, p).V
		for i := range vals {
			orig := vals[i]
			vals[i] = orig + eps
			set(t, acc, p, vals)
			jp := loss()
			vals[i] = orig - eps
			set(t, acc, p, vals)
			jm := loss()
			vals[i] = orig
			set(t, acc, p, vals)
			want := (jp - jm) / (2 * eps)
			if math.Abs(float64(got[i])-want) > 3e-3+1e-2*math.Abs(want) {
				t.Errorf("%s.DJDY.V[%d] = %v, finite difference gives %v", name, i, got[i], want)
			}
		}
	}
}

func TestTransformerOpGradients(t *testing.T) {
	type graph struct {
		out    *Value
		params map[string]*Value
	}
	cases := map[string]func(r *rand.Rand) graph{
		"Add broadcast": func(r *rand.Rand) graph {
			a, b := randParam(r, 2, 3, 4), randParam(r, 3, 4)
			return graph{Add(a, b), map[string]*Value{"a": a, "b": b}}
		},
		"Mul same shape": func(r *rand.Rand) graph {
			a, b := randParam(r, 2, 3), randParam(r, 2, 3)
			return graph{Mul(a, b), map[string]*Value{"a": a, "b": b}}
		},
		"Mul broadcast": func(r *rand.Rand) graph {
			a, b := randParam(r, 2, 3, 4), randParam(r, 4)
			return graph{Mul(a, b), map[string]*Value{"a": a, "b": b}}
		},
		"Mul shared input": func(r *rand.Rand) graph {
			a := randParam(r, 5)
			return graph{Mul(a, a), map[string]*Value{"a": a}}
		},
		"Slice": func(r *rand.Rand) graph {
			x := randParam(r, 2, 5, 3)
			return graph{Mul(Slice(x, 1, 1, 3), randParam(r, 2, 3, 3)), map[string]*Value{"x": x}}
		},
		"Split and Concat": func(r *rand.Rand) graph {
			// Swap the halves of x along axis 1, and append another value.
			x, y := randParam(r, 3, 4), randParam(r, 3, 2)
			parts := Split(x, 1, 1, 3)
			return graph{Mul(Concat(1, parts[1], y, parts[0]), randParam(r, 3, 6)), map[string]*Value{"x": x, "y": y}}
		},
		"Concat shared input": func(r *rand.Rand) graph {
			x := randParam(r, 2, 3)
			return graph{Mul(Concat(0, x, x), randParam(r, 4, 3)), map[string]*Value{"x": x}}
		},
		"Rope": func(r *rand.Rand) graph {
			x := randParam(r, 2, 3, 2, 4)
			angles := make([]float64, 3*2)
			for i := range angles {
				angles[i] = r.Float64() * 7
			}
			cos, sin := RopeAngles(angles, 3, 2)
			return graph{Rope(x, cos, sin), map[string]*Value{"x": x}}
		},
		"HeadAttention chunked": func(r *rand.Rand) graph {
			q, k, v := randParam(r, 1, 2, 5, 4), randParam(r, 1, 2, 3, 4), randParam(r, 1, 2, 3, 4)
			return graph{HeadAttention(q, k, v, 0.5, 2), map[string]*Value{"q": q, "k": k, "v": v}}
		},
		"FusedAttention": func(r *rand.Rand) graph {
			q, k, v := randParam(r, 1, 2, 5, 4), randParam(r, 1, 2, 3, 4), randParam(r, 1, 2, 3, 4)
			return graph{FusedAttention(q, k, v, 0.5), map[string]*Value{"q": q, "k": k, "v": v}}
		},
		"FusedAttention shared input": func(r *rand.Rand) graph {
			x := randParam(r, 2, 4, 3)
			return graph{FusedAttention(x, x, x, 0.5), map[string]*Value{"x": x}}
		},
		"GroupNorm": func(r *rand.Rand) graph {
			x, w, b := randParam(r, 2, 3, 2, 6), randParam(r, 6), randParam(r, 6)
			return graph{GroupNorm(x, 3, w, b, 1e-6), map[string]*Value{"x": x, "w": w, "b": b}}
		},
		"Upsample2x": func(r *rand.Rand) graph {
			x := randParam(r, 1, 2, 3, 2)
			return graph{Mul(Upsample2x(x), randParam(r, 1, 4, 6, 2)), map[string]*Value{"x": x}}
		},
		"Permute": func(r *rand.Rand) graph {
			x := randParam(r, 2, 3, 4)
			// Mul by a fixed tensor so the loss isn't symmetric in positions.
			return graph{Mul(Permute(x, 2, 0, 1), randParam(r, 4, 2, 3)), map[string]*Value{"x": x}}
		},
		"Softmax": func(r *rand.Rand) graph {
			x := randParam(r, 3, 5)
			return graph{Softmax(x), map[string]*Value{"x": x}}
		},
		"LayerNorm": func(r *rand.Rand) graph {
			x, w, b := randParam(r, 2, 3, 6), randParam(r, 6), randParam(r, 6)
			return graph{LayerNorm(x, w, b, 1e-5), map[string]*Value{"x": x, "w": w, "b": b}}
		},
		"RMSNorm": func(r *rand.Rand) graph {
			x, w := randParam(r, 3, 6), randParam(r, 6)
			return graph{RMSNorm(x, w, 1e-6), map[string]*Value{"x": x, "w": w}}
		},
		"Linear 3D": func(r *rand.Rand) graph {
			x, w, b := randParam(r, 2, 3, 4), randParam(r, 5, 4), randParam(r, 5)
			return graph{Linear(x, w, b), map[string]*Value{"x": x, "w": w, "b": b}}
		},
		"Linear no bias": func(r *rand.Rand) graph {
			x, w := randParam(r, 2, 3, 4), randParam(r, 5, 4)
			return graph{Linear(x, w, nil), map[string]*Value{"x": x, "w": w}}
		},
		"ConvTranspose2D": func(r *rand.Rand) graph {
			x, w, b := randParam(r, 2, 3, 2, 3), randParam(r, 3, 4, 3, 2), randParam(r, 2)
			p := conv.Params{StrideH: 3, StrideW: 2, PadH: 1, PadW: 1}
			return graph{ConvTranspose2D(x, w, b, p, 2, 1), map[string]*Value{"x": x, "w": w, "b": b}}
		},
		"Attention causal": func(r *rand.Rand) graph {
			q, k, v := randParam(r, 2, 4, 6), randParam(r, 2, 4, 6), randParam(r, 2, 4, 6)
			return graph{Attention(q, k, v, 2, 0.5, CausalMask(4)), map[string]*Value{"q": q, "k": k, "v": v}}
		},
		"Attention with bias": func(r *rand.Rand) graph {
			// A trainable per-head bias, like T5's relative position bias.
			q, k, v, bias := randParam(r, 1, 3, 4), randParam(r, 1, 5, 4), randParam(r, 1, 5, 4), randParam(r, 2, 3, 5)
			return graph{Attention(q, k, v, 2, 1, bias), map[string]*Value{"q": q, "k": k, "v": v, "bias": bias}}
		},
	}
	for _, f := range []act.Activation{act.GELUTanh, act.QuickGELU, act.SiLU, act.Tanh, act.Sigmoid, act.Softplus, act.SiTUGate, act.SiTUValue, act.SignedSqrt, act.Sin, act.GELU} {
		cases["Activate "+f.String()] = func(r *rand.Rand) graph {
			x := randParam(r, 3, 4)
			for i := range x.Init.V {
				x.Init.V[i] *= 3
			}
			return graph{Activate(f, x), map[string]*Value{"x": x}}
		}
	}
	for _, p := range []matmul.Params{
		{},
		{TransA: true, Scale: 0.5},
		{TransB: true},
		{TransA: true, TransB: true, Scale: -1.5},
	} {
		cases[fmt.Sprintf("MatMul %+v", p)] = func(r *rand.Rand) graph {
			const m, k, n = 3, 4, 2
			aShape, bShape := []int{2, m, k}, []int{2, k, n}
			if p.TransA {
				aShape = []int{2, k, m}
			}
			if p.TransB {
				bShape = []int{2, n, k}
			}
			a, b := randParam(r, aShape...), randParam(r, bShape...)
			return graph{MatMul(a, b, p), map[string]*Value{"a": a, "b": b}}
		}
	}

	for accName, acc := range testAccelerators(t) {
		for name, build := range cases {
			t.Run(accName+"/"+name, func(t *testing.T) {
				g := build(rand.New(rand.NewSource(1)))
				checkGradients(t, acc, g.out, g.params)
			})
		}
	}
}

// TestAttentionMatchesReference builds a CLIP-style pre-LN self-attention
// block with a causal mask, and checks its output against a direct float64
// implementation.  The gradient tests check each op's backward pass against
// its forward pass; this checks that the forward pass is wired up right (the
// head split, the transposes, and the mask).
func TestAttentionMatchesReference(t *testing.T) {
	const B, T, D, H = 2, 5, 8, 2
	const dh = D / H
	const eps = 1e-5
	scale := float32(1 / math.Sqrt(dh))

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(3))
			x := randParam(r, B, T, D)
			lnW, lnB := randParam(r, D), randParam(r, D)
			wq, bq := randParam(r, D, D), randParam(r, D)
			wk, bk := randParam(r, D, D), randParam(r, D)
			wv, bv := randParam(r, D, D), randParam(r, D)
			wo, bo := randParam(r, D, D), randParam(r, D)

			h := LayerNorm(x, lnW, lnB, eps)
			attn := Attention(Linear(h, wq, bq), Linear(h, wk, bk), Linear(h, wv, bv), H, scale, CausalMask(T))
			out := Add(x, Linear(attn, wo, bo))

			if err := ForwardEvaluate(acc, []*Value{out}); err != nil {
				t.Fatalf("ForwardEvaluate: %v", err)
			}
			got := get(t, out).V

			// Reference, in float64.
			f := func(v *Value) []float64 { return toF64(v.Init.V) }
			xv := f(x)
			linear := func(in []float64, w, b []float64) []float64 {
				rows := len(in) / D
				o := make([]float64, rows*D)
				for rr := 0; rr < rows; rr++ {
					for i := 0; i < D; i++ {
						s := b[i]
						for j := 0; j < D; j++ {
							s += w[i*D+j] * in[rr*D+j]
						}
						o[rr*D+i] = s
					}
				}
				return o
			}
			hv := make([]float64, len(xv))
			lw, lb := f(lnW), f(lnB)
			for rr := 0; rr < B*T; rr++ {
				row := xv[rr*D : rr*D+D]
				var mean, sq float64
				for _, v := range row {
					mean += v
				}
				mean /= D
				for _, v := range row {
					sq += (v - mean) * (v - mean)
				}
				rstd := 1 / math.Sqrt(sq/D+eps)
				for i, v := range row {
					hv[rr*D+i] = (v-mean)*rstd*lw[i] + lb[i]
				}
			}
			qv, kv, vv := linear(hv, f(wq), f(bq)), linear(hv, f(wk), f(bk)), linear(hv, f(wv), f(bv))
			av := make([]float64, B*T*D)
			for b := 0; b < B; b++ {
				for hd := 0; hd < H; hd++ {
					for i := 0; i < T; i++ {
						// Causal: attend to j <= i.
						scores := make([]float64, i+1)
						m := math.Inf(-1)
						for j := 0; j <= i; j++ {
							var s float64
							for d := 0; d < dh; d++ {
								s += qv[(b*T+i)*D+hd*dh+d] * kv[(b*T+j)*D+hd*dh+d]
							}
							scores[j] = s * float64(scale)
							m = math.Max(m, scores[j])
						}
						var sum float64
						for j := range scores {
							scores[j] = math.Exp(scores[j] - m)
							sum += scores[j]
						}
						for d := 0; d < dh; d++ {
							var o float64
							for j := range scores {
								o += scores[j] / sum * vv[(b*T+j)*D+hd*dh+d]
							}
							av[(b*T+i)*D+hd*dh+d] = o
						}
					}
				}
			}
			want := linear(av, f(wo), f(bo))
			for i := range want {
				want[i] += xv[i]
				if math.Abs(float64(got[i])-want[i]) > 1e-4*(1+math.Abs(want[i])) {
					t.Fatalf("out.V[%d] = %v, want %v", i, got[i], want[i])
				}
			}
		})
	}
}

func toF64(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}
