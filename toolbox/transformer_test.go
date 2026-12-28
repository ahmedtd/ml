package toolbox

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Conformance tests for the transformer operations: each is checked on every
// Accelerator against a float64 reference.

// checkRel compares got against want with a tolerance relative to scale[i]
// (or to the largest |want| if scale is nil), for ops whose float32 error
// isn't well described by a sum of absolute terms.
func checkRel(t *testing.T, name string, got *array.AF32, want []float64, tol float64) {
	t.Helper()
	if len(got.V) != len(want) {
		t.Fatalf("%s has %d elements, want %d", name, len(got.V), len(want))
	}
	for i := range want {
		if d := math.Abs(float64(got.V[i]) - want[i]); d > tol*(1+math.Abs(want[i])) || math.IsNaN(float64(got.V[i])) {
			t.Fatalf("%s.V[%d] = %v, want %v", name, i, got.V[i], want[i])
		}
	}
}

func alloc(t *testing.T, acc Accelerator, shape ...int) Tensor {
	t.Helper()
	tt, err := acc.Alloc(shape...)
	if err != nil {
		t.Fatalf("Alloc(%v): %v", shape, err)
	}
	return tt
}

func wantErr(t *testing.T, what string, err error, substr string) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), substr) {
		t.Errorf("%s: err = %v, want containing %q", what, err, substr)
	}
}

func TestBroadcastOps(t *testing.T) {
	aShape := []int{1, 2, 3, 4}
	for accName, acc := range testAccelerators(t) {
		// {2, 3, 4} has as many elements as a, but a shorter shape.
		for _, bShape := range [][]int{{4}, {3, 4}, {2, 3, 4}, {1, 2, 3, 4}, {}} {
			t.Run(fmt.Sprintf("%s/b%v", accName, bShape), func(t *testing.T) {
				r := rand.New(rand.NewSource(1))
				a, b := randAF32(r, aShape...), randAF32(r, bShape...)
				if len(bShape) == 0 {
					b = &array.AF32{V: []float32{r.Float32()}, Shape: []int{}}
				}
				g := randAF32(r, aShape...)
				nb := len(b.V)
				aT, bT, gT := up(t, acc, a), up(t, acc, b), up(t, acc, g)

				wantAdd := make([]float64, len(a.V))
				wantMul := make([]float64, len(a.V))
				for i := range a.V {
					wantAdd[i] = float64(a.V[i]) + float64(b.V[i%nb])
					wantMul[i] = float64(a.V[i]) * float64(b.V[i%nb])
				}

				yT := up(t, acc, filled(42, aShape...))
				if err := acc.Add(aT, bT, yT); err != nil {
					t.Fatalf("Add: %v", err)
				}
				checkRel(t, "Add", down(t, acc, yT), wantAdd, 1e-6)
				if err := acc.Mul(aT, bT, yT); err != nil {
					t.Fatalf("Mul: %v", err)
				}
				checkRel(t, "Mul", down(t, acc, yT), wantMul, 1e-6)

				// MulAddInto: dst (a's shape) += g * b.
				prior := randAF32(r, aShape...)
				want, absSum := startFrom(prior)
				for i := range want {
					p := float64(g.V[i]) * float64(b.V[i%nb])
					want[i] += p
					absSum[i] += math.Abs(p)
				}
				dT := up(t, acc, prior)
				if err := acc.MulAddInto(gT, bT, dT); err != nil {
					t.Fatalf("MulAddInto: %v", err)
				}
				checkClose(t, "MulAddInto", down(t, acc, dT), want, absSum)

				// MulSumInto: dst (b's shape) += sum over rows of g * a.
				// BackpropDjdb: dst (b's shape) += sum over rows of g.
				priorB := randAF32(r, max(nb, 1))
				priorB.Shape = bShape
				wantMS, absMS := startFrom(priorB)
				wantDB, absDB := startFrom(priorB)
				for i := range a.V {
					p := float64(g.V[i]) * float64(a.V[i])
					wantMS[i%nb] += p
					absMS[i%nb] += math.Abs(p)
					wantDB[i%nb] += float64(g.V[i])
					absDB[i%nb] += math.Abs(float64(g.V[i]))
				}
				msT := up(t, acc, priorB)
				if err := acc.MulSumInto(gT, aT, msT); err != nil {
					t.Fatalf("MulSumInto: %v", err)
				}
				checkClose(t, "MulSumInto", down(t, acc, msT), wantMS, absMS)
				dbT := up(t, acc, priorB)
				if err := acc.BackpropDjdb(gT, dbT); err != nil {
					t.Fatalf("BackpropDjdb: %v", err)
				}
				checkClose(t, "BackpropDjdb", down(t, acc, dbT), wantDB, absDB)
			})
		}

		t.Run(accName+"/errors", func(t *testing.T) {
			a := alloc(t, acc, 2, 3, 4)
			y := alloc(t, acc, 2, 3, 4)
			wantErr(t, "Add non-suffix", acc.Add(a, alloc(t, acc, 2, 3), y), "suffix")
			wantErr(t, "Add same size, not suffix", acc.Add(a, alloc(t, acc, 4, 3, 2), y), "suffix")
			wantErr(t, "Mul non-suffix", acc.Mul(a, alloc(t, acc, 3), y), "suffix")
			wantErr(t, "Add bad y", acc.Add(a, alloc(t, acc, 4), alloc(t, acc, 3, 4)), "shape")
			wantErr(t, "BackpropDjdb non-suffix", acc.BackpropDjdb(a, alloc(t, acc, 2)), "suffix")
			wantErr(t, "MulSumInto mismatched", acc.MulSumInto(a, alloc(t, acc, 3, 4), alloc(t, acc, 4)), "shape")
		})
	}
}

func TestActivations(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		for _, f := range []act.Activation{act.GELUTanh, act.QuickGELU, act.SiLU, act.Tanh, act.Sigmoid, act.Softplus, act.SiTUGate, act.SiTUValue, act.SignedSqrt, act.Sin, act.GELU} {
			t.Run(fmt.Sprintf("%s/%v", accName, f), func(t *testing.T) {
				r := rand.New(rand.NewSource(2))
				x := randAF32(r, 5, 67)
				for i := range x.V {
					x.V[i] *= 8 // Cover the tails, where tanh and exp saturate.
				}
				g := randAF32(r, 5, 67)
				prior := randAF32(r, 5, 67)
				wantY := make([]float64, len(x.V))
				wantD, _ := startFrom(prior)
				for i, v := range x.V {
					wantY[i] = f.F(float64(v))
					wantD[i] += float64(g.V[i]) * f.DF(float64(v))
				}

				xT, yT := up(t, acc, x), alloc(t, acc, 5, 67)
				if err := acc.Activation(f, xT, yT); err != nil {
					t.Fatalf("Activation: %v", err)
				}
				checkRel(t, "y", down(t, acc, yT), wantY, 1e-5)
				dT := up(t, acc, prior)
				if err := acc.ActivationBackprop(f, xT, up(t, acc, g), dT); err != nil {
					t.Fatalf("ActivationBackprop: %v", err)
				}
				checkRel(t, "djdx", down(t, acc, dT), wantD, 1e-5)
			})
		}
		t.Run(accName+"/invalid", func(t *testing.T) {
			x := alloc(t, acc, 3)
			wantErr(t, "Activation(0)", acc.Activation(0, x, alloc(t, acc, 3)), "invalid activation")
		})
	}
}

func TestMatMul(t *testing.T) {
	type mmCase struct {
		batch   []int
		m, k, n int
	}
	cases := []mmCase{
		{nil, 1, 1, 1},
		{nil, 3, 5, 7},
		{[]int{2}, 17, 33, 16},
		{[]int{2, 3}, 5, 64, 9},
		{[]int{1}, 77, 64, 77},   // CLIP attention scores, one head.
		{nil, 4, 0, 3},           // Empty sum: y = 0.
		{[]int{2}, 150, 37, 260}, // More than one of the GPU's largest tiles.
	}
	shape := func(batch []int, r, c int) []int {
		return append(append([]int(nil), batch...), r, c)
	}

	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			for _, p := range []matmul.Params{
				{},
				{TransA: true},
				{TransB: true, Scale: 0.125},
				{TransA: true, TransB: true, Accumulate: true},
				{Accumulate: true, Scale: -2},
			} {
				t.Run(fmt.Sprintf("%s/%v_m%d_k%d_n%d/%+v", accName, c.batch, c.m, c.k, c.n, p), func(t *testing.T) {
					r := rand.New(rand.NewSource(3))
					aShape, bShape := shape(c.batch, c.m, c.k), shape(c.batch, c.k, c.n)
					if p.TransA {
						aShape = shape(c.batch, c.k, c.m)
					}
					if p.TransB {
						bShape = shape(c.batch, c.n, c.k)
					}
					yShape := shape(c.batch, c.m, c.n)
					a, b := randOrEmpty(r, aShape...), randOrEmpty(r, bShape...)
					prior := randAF32(r, yShape...)
					g, err := matmul.NewGeometry("a", aShape, "b", bShape, "y", yShape, p)
					if err != nil {
						t.Fatal(err)
					}

					want := make([]float64, len(prior.V))
					absSum := make([]float64, len(prior.V))
					if p.Accumulate {
						want, absSum = startFrom(prior)
					}
					s := float64(p.EffectiveScale())
					for bi := 0; bi < g.Batch; bi++ {
						for i := 0; i < g.M; i++ {
							for j := 0; j < g.N; j++ {
								yi := g.YIndex(bi, i, j)
								for k := 0; k < g.K; k++ {
									v := s * float64(a.V[g.AIndex(bi, i, k)]) * float64(b.V[g.BIndex(bi, k, j)])
									want[yi] += v
									absSum[yi] += math.Abs(v)
								}
							}
						}
					}

					yT := up(t, acc, prior)
					if err := acc.MatMul(up(t, acc, a), up(t, acc, b), yT, p); err != nil {
						t.Fatalf("MatMul: %v", err)
					}
					checkClose(t, "y", down(t, acc, yT), want, absSum)
				})
			}
		}

		t.Run(accName+"/errors", func(t *testing.T) {
			a := alloc(t, acc, 2, 3, 4)
			wantErr(t, "inner mismatch", acc.MatMul(a, alloc(t, acc, 2, 5, 6), alloc(t, acc, 2, 3, 6), matmul.Params{}), "inner dimensions")
			wantErr(t, "batch mismatch", acc.MatMul(a, alloc(t, acc, 3, 4, 6), alloc(t, acc, 2, 3, 6), matmul.Params{}), "batch dimensions")
			wantErr(t, "bad y", acc.MatMul(a, alloc(t, acc, 2, 4, 6), alloc(t, acc, 2, 6, 3), matmul.Params{}), "want (..., 3, 6)")
			wantErr(t, "rank 1", acc.MatMul(alloc(t, acc, 4), alloc(t, acc, 4, 1), alloc(t, acc, 1, 1), matmul.Params{}), "rank at least 2")
			sq := alloc(t, acc, 3, 3)
			wantErr(t, "aliased", acc.MatMul(sq, alloc(t, acc, 3, 3), sq, matmul.Params{}), "must not also be an input")
		})
	}
}

func TestPermute(t *testing.T) {
	cases := []struct {
		shape, perm []int
	}{
		{[]int{5}, []int{0}},
		{[]int{3, 4}, []int{1, 0}},
		{[]int{2, 3, 4, 5}, []int{0, 2, 1, 3}}, // (B, T, H, D) <-> (B, H, T, D)
		{[]int{2, 3, 4, 5}, []int{3, 1, 0, 2}},
		{[]int{7, 7, 3}, []int{2, 0, 1}}, // T5 relative bias (T, T, H) -> (H, T, T)
		{[]int{2, 1, 3, 1, 2}, []int{4, 3, 2, 1, 0}},
	}
	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			for _, accumulate := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%v_%v_acc%v", accName, c.shape, c.perm, accumulate), func(t *testing.T) {
					r := rand.New(rand.NewSource(4))
					x := randAF32(r, c.shape...)
					outShape, err := tensor.PermuteShape(c.shape, c.perm)
					if err != nil {
						t.Fatal(err)
					}
					prior := randAF32(r, outShape...)

					want := make([]float64, len(x.V))
					if accumulate {
						want, _ = startFrom(prior)
					}
					xStrides, yStrides := tensor.Strides(c.shape), tensor.Strides(outShape)
					for xi, v := range x.V {
						yi := 0
						for d, p := range c.perm {
							yi += (xi / xStrides[p] % c.shape[p]) * yStrides[d]
						}
						want[yi] += float64(v)
					}

					yT := up(t, acc, prior)
					if err := acc.Permute(up(t, acc, x), yT, c.perm, accumulate); err != nil {
						t.Fatalf("Permute: %v", err)
					}
					checkRel(t, "y", down(t, acc, yT), want, 1e-6)
				})
			}
		}

		t.Run(accName+"/errors", func(t *testing.T) {
			x := alloc(t, acc, 2, 3)
			wantErr(t, "not a permutation", acc.Permute(x, alloc(t, acc, 2, 3), []int{0, 0}, false), "not a permutation")
			wantErr(t, "wrong length", acc.Permute(x, alloc(t, acc, 2, 3), []int{0}, false), "length")
			wantErr(t, "bad y", acc.Permute(x, alloc(t, acc, 2, 3), []int{1, 0}, false), "shape")
			big := make([]int, tensor.MaxPermuteRank+1)
			perm := make([]int, len(big))
			for i := range big {
				big[i], perm[i] = 1, i
			}
			wantErr(t, "rank", acc.Permute(alloc(t, acc, big...), alloc(t, acc, big...), perm, false), "exceeds maximum")
		})
	}
}

func TestSoftmax(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		for _, shape := range [][]int{{1, 1}, {3, 5}, {2, 4, 77}, {2, 300}, {1030}} {
			t.Run(fmt.Sprintf("%s/%v", accName, shape), func(t *testing.T) {
				r := rand.New(rand.NewSource(5))
				x := randAF32(r, shape...)
				n := shape[len(shape)-1]
				for i := range x.V {
					x.V[i] = x.V[i]*10 + 500 // Large values need the max subtraction.
					// A causal-style mask: mask out the upper part of each row,
					// keeping at least the first element.
					if i%n > 0 && (i/n)%2 == 1 && i%n > n/2 {
						x.V[i] = -1e30
					}
				}
				g := randAF32(r, shape...)
				prior := randAF32(r, shape...)

				wantY := make([]float64, len(x.V))
				wantD, _ := startFrom(prior)
				for off := 0; off < len(x.V); off += n {
					m := math.Inf(-1)
					for _, v := range x.V[off : off+n] {
						m = math.Max(m, float64(v))
					}
					var sum float64
					for i := off; i < off+n; i++ {
						wantY[i] = math.Exp(float64(x.V[i]) - m)
						sum += wantY[i]
					}
					var dot float64
					for i := off; i < off+n; i++ {
						wantY[i] /= sum
						dot += wantY[i] * float64(g.V[i])
					}
					for i := off; i < off+n; i++ {
						wantD[i] += wantY[i] * (float64(g.V[i]) - dot)
					}
				}

				xT, yT := up(t, acc, x), alloc(t, acc, shape...)
				if err := acc.Softmax(xT, yT); err != nil {
					t.Fatalf("Softmax: %v", err)
				}
				y := down(t, acc, yT)
				checkRel(t, "y", y, wantY, 1e-5)

				dT := up(t, acc, prior)
				if err := acc.SoftmaxBackprop(yT, up(t, acc, g), dT); err != nil {
					t.Fatalf("SoftmaxBackprop: %v", err)
				}
				checkRel(t, "djdx", down(t, acc, dT), wantD, 1e-5)
			})
		}
		t.Run(accName+"/rank0", func(t *testing.T) {
			wantErr(t, "Softmax rank 0", acc.Softmax(alloc(t, acc), alloc(t, acc)), "rank at least 1")
		})
	}
}

func TestNormalize(t *testing.T) {
	const eps = 1e-5
	for accName, acc := range testAccelerators(t) {
		for _, shape := range [][]int{{1, 1}, {3, 7}, {2, 77, 768}, {2, 1030}} {
			for _, center := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s/%v_center%v", accName, shape, center), func(t *testing.T) {
					r := rand.New(rand.NewSource(6))
					x := randAF32(r, shape...)
					for i := range x.V {
						x.V[i] = x.V[i]*3 + 2 // Nonzero mean, to exercise centering.
					}
					g := randAF32(r, shape...)
					prior := randAF32(r, shape...)
					n := shape[len(shape)-1]

					wantY := make([]float64, len(x.V))
					wantD, _ := startFrom(prior)
					for off := 0; off < len(x.V); off += n {
						var mean float64
						if center {
							for _, v := range x.V[off : off+n] {
								mean += float64(v)
							}
							mean /= float64(n)
						}
						var sq float64
						for _, v := range x.V[off : off+n] {
							sq += (float64(v) - mean) * (float64(v) - mean)
						}
						rstd := 1 / math.Sqrt(sq/float64(n)+eps)
						var mg, mgx float64
						for i := off; i < off+n; i++ {
							wantY[i] = (float64(x.V[i]) - mean) * rstd
							mg += float64(g.V[i])
							mgx += float64(g.V[i]) * wantY[i]
						}
						mg, mgx = mg/float64(n), mgx/float64(n)
						if !center {
							mg = 0
						}
						for i := off; i < off+n; i++ {
							wantD[i] += rstd * (float64(g.V[i]) - mg - wantY[i]*mgx)
						}
					}

					xT, yT := up(t, acc, x), alloc(t, acc, shape...)
					if err := acc.Normalize(xT, yT, eps, center); err != nil {
						t.Fatalf("Normalize: %v", err)
					}
					checkRel(t, "y", down(t, acc, yT), wantY, 1e-4)
					dT := up(t, acc, prior)
					if err := acc.NormalizeBackprop(xT, up(t, acc, g), dT, eps, center); err != nil {
						t.Fatalf("NormalizeBackprop: %v", err)
					}
					checkRel(t, "djdx", down(t, acc, dT), wantD, 1e-4)
				})
			}
		}
	}
}

// TestDenseLeadingDims checks that the dense operations treat x (B, T, in)
// exactly like its flattening (B*T, in).
func TestDenseLeadingDims(t *testing.T) {
	const B, T, in, out = 2, 5, 19, 7
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(7))
			x, w, b, g := randAF32(r, B, T, in), randAF32(r, out, in), randAF32(r, out), randAF32(r, B, T, out)
			flat := func(a *array.AF32, cols int) *array.AF32 {
				return &array.AF32{V: a.V, Shape: []int{len(a.V) / cols, cols}}
			}
			wT, bT := up(t, acc, w), up(t, acc, b)

			y3, y2 := alloc(t, acc, B, T, out), alloc(t, acc, B*T, out)
			if err := acc.Dense(wT, up(t, acc, x), bT, y3); err != nil {
				t.Fatalf("Dense 3D: %v", err)
			}
			if err := acc.Dense(wT, up(t, acc, flat(x, in)), bT, y2); err != nil {
				t.Fatalf("Dense 2D: %v", err)
			}
			want := down(t, acc, y2)
			checkRel(t, "y", down(t, acc, y3), toF64(want.V), 0)

			dw3, dw2 := alloc(t, acc, out, in), alloc(t, acc, out, in)
			if err := acc.BackpropDjdw(up(t, acc, x), up(t, acc, g), dw3); err != nil {
				t.Fatalf("BackpropDjdw 3D: %v", err)
			}
			if err := acc.BackpropDjdw(up(t, acc, flat(x, in)), up(t, acc, flat(g, out)), dw2); err != nil {
				t.Fatalf("BackpropDjdw 2D: %v", err)
			}
			checkRel(t, "djdw", down(t, acc, dw3), toF64(down(t, acc, dw2).V), 0)

			dx3, dx2 := alloc(t, acc, B, T, in), alloc(t, acc, B*T, in)
			if err := acc.BackpropDjdx(up(t, acc, g), wT, dx3); err != nil {
				t.Fatalf("BackpropDjdx 3D: %v", err)
			}
			if err := acc.BackpropDjdx(up(t, acc, flat(g, out)), wT, dx2); err != nil {
				t.Fatalf("BackpropDjdx 2D: %v", err)
			}
			checkRel(t, "djdx", down(t, acc, dx3), toF64(down(t, acc, dx2).V), 0)

			wantErr(t, "y wrong leading dims", acc.Dense(wT, up(t, acc, x), bT, alloc(t, acc, T, B, out)), "shape")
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

// randOrEmpty is randAF32, but allows zero-size dimensions.
func randOrEmpty(r *rand.Rand, shape ...int) *array.AF32 {
	if tensor.Size(shape) == 0 {
		return &array.AF32{V: []float32{}, Shape: shape}
	}
	return randAF32(r, shape...)
}

func TestAttention(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		for _, c := range []struct {
			batch     []int
			tq, tk, d int
		}{{nil, 1, 1, 1}, {[]int{3}, 5, 7, 4}, {[]int{2, 3}, 70, 33, 17}, {[]int{2}, 16, 300, 32}} {
			t.Run(fmt.Sprintf("%s/%v", accName, c), func(t *testing.T) {
				r := rand.New(rand.NewSource(6))
				shape := func(t int) []int { return append(slices.Clone(c.batch), t, c.d) }
				q, k, v := randAF32(r, shape(c.tq)...), randAF32(r, shape(c.tk)...), randAF32(r, shape(c.tk)...)
				qT, kT, vT, yT := up(t, acc, q), up(t, acc, k), up(t, acc, v), alloc(t, acc, shape(c.tq)...)
				const scale = 3
				if err := acc.Attention(qT, kT, vT, yT, scale); err != nil {
					t.Fatal(err)
				}
				want := make([]float64, len(q.V))
				probs := make([]float64, c.tk)
				for i := range len(q.V) / c.d {
					b := i / c.tq * c.tk // the batch's first key
					var sum float64
					for j := range probs {
						var s float64
						for d := range c.d {
							s += float64(q.V[i*c.d+d]) * float64(k.V[(b+j)*c.d+d])
						}
						probs[j] = math.Exp(scale * s)
						sum += probs[j]
					}
					for j, p := range probs {
						for d := range c.d {
							want[i*c.d+d] += p / sum * float64(v.V[(b+j)*c.d+d])
						}
					}
				}
				for i, g := range down(t, acc, yT).V {
					if math.Abs(float64(g)-want[i]) > 1e-5 {
						t.Fatalf("y[%d] = %v, want %v", i, g, want[i])
					}
				}
			})
		}
		t.Run(accName+"/errors", func(t *testing.T) {
			q, k := alloc(t, acc, 2, 3, 4), alloc(t, acc, 2, 5, 4)
			wantErr(t, "bad v", acc.Attention(q, k, q, alloc(t, acc, 2, 3, 4), 1), "inconsistent")
			wantErr(t, "bad y", acc.Attention(q, k, k, alloc(t, acc, 2, 5, 4), 1), "inconsistent")
			wantErr(t, "bad batch", acc.Attention(alloc(t, acc, 1, 3, 4), k, k, alloc(t, acc, 1, 3, 4), 1), "inconsistent")
			wantErr(t, "y is q", acc.Attention(q, k, k, q, 1), "y")
			wantErr(t, "no keys", acc.Attention(q, alloc(t, acc, 2, 0, 4), alloc(t, acc, 2, 0, 4), alloc(t, acc, 2, 3, 4), 1), "at least one key")
		})
	}
}
