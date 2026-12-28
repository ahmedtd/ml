package toolbox

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/vkops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

var (
	_ Accelerator = simdops.Accelerator{}
	_ Accelerator = (*wgpuops.Accelerator)(nil)
	_ Accelerator = (*vkops.Accelerator)(nil)
)

// testAccelerators returns every Accelerator implementation that can run in
// this environment, keyed by name.
func testAccelerators(t *testing.T) map[string]Accelerator {
	t.Helper()
	accs := map[string]Accelerator{
		"simd": simdops.Accelerator{},
	}
	wacc, err := wgpuops.NewAccelerator(nil)
	if errors.Is(err, wgpuops.ErrNoAdapter) {
		t.Logf("Skipping wgpu accelerator: %v", err)
	} else if err != nil {
		t.Fatalf("wgpuops.NewAccelerator: %v", err)
	} else {
		t.Cleanup(wacc.Close)
		accs["wgpu"] = wacc
	}
	vacc, err := vkops.NewAccelerator(nil)
	if errors.Is(err, vkops.ErrNoDevice) {
		t.Logf("Skipping Vulkan accelerator: %v", err)
	} else if err != nil {
		t.Fatalf("vkops.NewAccelerator: %v", err)
	} else {
		t.Cleanup(vacc.Close)
		accs["vulkan"] = vacc
	}
	for _, open := range platformAccelerators {
		if name, acc := open(t); acc != nil {
			accs[name] = acc
		}
	}
	return accs
}

// platformAccelerators open the accelerators that only build on some
// platforms (see accelerator_metal_test.go), returning a nil Accelerator if
// there's no device.
var platformAccelerators []func(t *testing.T) (string, Accelerator)

func randAF32(r *rand.Rand, shape ...int) *array.AF32 {
	t := array.MakeAF32(shape...)
	for i := range t.V {
		t.V[i] = r.Float32()*2 - 1
	}
	return t
}

// up allocates a tensor on acc holding a copy of a.
func up(t *testing.T, acc Accelerator, a *array.AF32) Tensor {
	t.Helper()
	tt, err := acc.Alloc(a.Shape...)
	if err != nil {
		t.Fatalf("Alloc(%v): %v", a.Shape, err)
	}
	if err := acc.Upload(tt, a); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	return tt
}

// down downloads tt from acc.
func down(t *testing.T, acc Accelerator, tt Tensor) *array.AF32 {
	t.Helper()
	a := &array.AF32{V: make([]float32, tensor.Size(tt.Shape())), Shape: slices.Clone(tt.Shape())}
	if err := acc.Download(a, tt); err != nil {
		t.Fatalf("Download: %v", err)
	}
	return a
}

// filled returns an array of the given shape with every element v.
func filled(v float32, shape ...int) *array.AF32 {
	a := array.MakeAF32(shape...)
	for i := range a.V {
		a.V[i] = v
	}
	return a
}

// checkClose compares got against a float64 reference.  absSum is the sum of
// absolute values of the terms that went into each reference element;
// implementations accumulate in float32 in different orders, so the allowed
// error scales with it.
func checkClose(t *testing.T, name string, got *array.AF32, want, absSum []float64) {
	t.Helper()
	if len(got.V) != len(want) {
		t.Fatalf("%s has %d elements, want %d", name, len(got.V), len(want))
	}
	for i := range want {
		if math.Abs(float64(got.V[i])-want[i]) > 1e-5*absSum[i]+1e-6 {
			t.Fatalf("%s.V[%d] = %v, want %v", name, i, got.V[i], want[i])
		}
	}
}

// startFrom returns reference accumulators initialized from prior, the
// initial contents of an output that a gradient operation adds into.
func startFrom(prior *array.AF32) (want, absSum []float64) {
	want = make([]float64, len(prior.V))
	absSum = make([]float64, len(prior.V))
	for i, v := range prior.V {
		want[i] = float64(v)
		absSum[i] = math.Abs(float64(v))
	}
	return want, absSum
}

// TestAcceleratorConformance checks every Accelerator implementation's dense
// layer operations against float64 reference computations.
func TestAcceleratorConformance(t *testing.T) {
	// (batchSize, inputSize, outputSize).  Includes sizes that aren't
	// multiples of the SIMD widths (8, 32) or the GPU tile size (16).
	cases := [][3]int{
		{1, 1, 1},
		{3, 5, 7},
		{8, 32, 16},
		{33, 65, 17},
		{64, 784, 256},
		// Few rows: the GPU's matrix-vector kernel.
		{1, 2560, 9},
		{2, 1029, 21},
		{4, 37, 1000},
	}

	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			batchSize, inputSize, outputSize := c[0], c[1], c[2]
			t.Run(fmt.Sprintf("%s/b%d_in%d_out%d", accName, batchSize, inputSize, outputSize), func(t *testing.T) {
				r := rand.New(rand.NewSource(1))
				x := randAF32(r, batchSize, inputSize)
				w := randAF32(r, outputSize, inputSize)
				b := randAF32(r, outputSize)
				djdy := randAF32(r, batchSize, outputSize)
				xT, wT, bT, djdyT := up(t, acc, x), up(t, acc, w), up(t, acc, b), up(t, acc, djdy)

				// Dense overwrites its output.
				yT := up(t, acc, filled(42, batchSize, outputSize))
				if err := acc.Dense(wT, xT, bT, yT); err != nil {
					t.Fatalf("Dense: %v", err)
				}
				want := make([]float64, batchSize*outputSize)
				absSum := make([]float64, batchSize*outputSize)
				for k := range batchSize {
					for i := range outputSize {
						want[k*outputSize+i] = float64(b.V[i])
						absSum[k*outputSize+i] = math.Abs(float64(b.V[i]))
						for j := range inputSize {
							p := float64(w.At2(i, j)) * float64(x.At2(k, j))
							want[k*outputSize+i] += p
							absSum[k*outputSize+i] += math.Abs(p)
						}
					}
				}
				checkClose(t, "Dense", down(t, acc, yT), want, absSum)

				// The gradient operations add into their outputs, so start
				// them from random values.
				djdw0 := randAF32(r, outputSize, inputSize)
				djdwT := up(t, acc, djdw0)
				if err := acc.BackpropDjdw(xT, djdyT, djdwT); err != nil {
					t.Fatalf("BackpropDjdw: %v", err)
				}
				want, absSum = startFrom(djdw0)
				for i := range outputSize {
					for j := range inputSize {
						for k := range batchSize {
							p := float64(djdy.At2(k, i)) * float64(x.At2(k, j))
							want[i*inputSize+j] += p
							absSum[i*inputSize+j] += math.Abs(p)
						}
					}
				}
				checkClose(t, "BackpropDjdw", down(t, acc, djdwT), want, absSum)

				djdb0 := randAF32(r, outputSize)
				djdbT := up(t, acc, djdb0)
				if err := acc.BackpropDjdb(djdyT, djdbT); err != nil {
					t.Fatalf("BackpropDjdb: %v", err)
				}
				want, absSum = startFrom(djdb0)
				for i := range outputSize {
					for k := range batchSize {
						p := float64(djdy.At2(k, i))
						want[i] += p
						absSum[i] += math.Abs(p)
					}
				}
				checkClose(t, "BackpropDjdb", down(t, acc, djdbT), want, absSum)

				djdx0 := randAF32(r, batchSize, inputSize)
				djdxT := up(t, acc, djdx0)
				if err := acc.BackpropDjdx(djdyT, wT, djdxT); err != nil {
					t.Fatalf("BackpropDjdx: %v", err)
				}
				want, absSum = startFrom(djdx0)
				for k := range batchSize {
					for j := range inputSize {
						for i := range outputSize {
							p := float64(djdy.At2(k, i)) * float64(w.At2(i, j))
							want[k*inputSize+j] += p
							absSum[k*inputSize+j] += math.Abs(p)
						}
					}
				}
				checkClose(t, "BackpropDjdx", down(t, acc, djdxT), want, absSum)
			})
		}
	}
}

// TestBackpropDjdbHigherRank checks that BackpropDjdb sums over all leading
// dimensions, as a conv layer's bias gradient needs.
func TestBackpropDjdbHigherRank(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(2))
			djdy := randAF32(r, 3, 5, 4, 6)
			djdbT, err := acc.Alloc(6)
			if err != nil {
				t.Fatal(err)
			}
			if err := acc.BackpropDjdb(up(t, acc, djdy), djdbT); err != nil {
				t.Fatalf("BackpropDjdb: %v", err)
			}
			want, absSum := make([]float64, 6), make([]float64, 6)
			for i, v := range djdy.V {
				want[i%6] += float64(v)
				absSum[i%6] += math.Abs(float64(v))
			}
			checkClose(t, "djdb", down(t, acc, djdbT), want, absSum)

			if err := acc.BackpropDjdb(up(t, acc, djdy), up(t, acc, array.MakeAF32(5))); err == nil {
				t.Errorf("BackpropDjdb with mismatched djdb: got nil error")
			}
		})
	}
}

// TestElementwise checks the elementwise operations, on sizes that do and
// don't fill the GPU's workgroups, including one large enough for the
// kernels' grid-stride loops.
func TestElementwise(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		for _, shape := range [][]int{{1}, {7}, {257}, {3, 5}, {2, 3, 4}, {1_000_003}} {
			t.Run(fmt.Sprintf("%s/%v", accName, shape), func(t *testing.T) {
				r := rand.New(rand.NewSource(3))
				a, b := randAF32(r, shape...), randAF32(r, shape...)
				a.V[0] = 0 // ReLU's gradient at exactly 0 is 0.
				aT, bT := up(t, acc, a), up(t, acc, b)
				n := len(a.V)

				check := func(name string, got *array.AF32, want func(i int) float32) {
					t.Helper()
					for i := range n {
						if w := want(i); got.V[i] != w {
							t.Fatalf("%s.V[%d] = %v, want %v", name, i, got.V[i], w)
						}
					}
				}

				yT := up(t, acc, filled(42, shape...))
				if err := acc.Add(aT, bT, yT); err != nil {
					t.Fatalf("Add: %v", err)
				}
				check("Add", down(t, acc, yT), func(i int) float32 { return a.V[i] + b.V[i] })

				if err := acc.ReLU(aT, yT); err != nil {
					t.Fatalf("ReLU: %v", err)
				}
				check("ReLU", down(t, acc, yT), func(i int) float32 { return max(a.V[i], 0) })

				// djdx starts from b, and gains a's gradient where a > 0.
				djdyT := up(t, acc, filled(0.5, shape...))
				djdxT := up(t, acc, b)
				if err := acc.ReLUBackprop(aT, djdyT, djdxT); err != nil {
					t.Fatalf("ReLUBackprop: %v", err)
				}
				check("ReLUBackprop", down(t, acc, djdxT), func(i int) float32 {
					if a.V[i] > 0 {
						return b.V[i] + 0.5
					}
					return b.V[i]
				})

				// AddInto and Copy work across shapes with the same size.
				flatT := up(t, acc, a)
				flatT2, err := acc.Alloc(n)
				if err != nil {
					t.Fatal(err)
				}
				if err := acc.Copy(flatT2, flatT); err != nil {
					t.Fatalf("Copy: %v", err)
				}
				check("Copy", down(t, acc, flatT2), func(i int) float32 { return a.V[i] })
				if err := acc.AddInto(flatT2, bT); err != nil {
					t.Fatalf("AddInto: %v", err)
				}
				check("AddInto", down(t, acc, flatT2), func(i int) float32 { return a.V[i] + b.V[i] })

				if err := acc.Zero(flatT2); err != nil {
					t.Fatalf("Zero: %v", err)
				}
				check("Zero", down(t, acc, flatT2), func(int) float32 { return 0 })

				// Mismatched shapes are rejected.
				other, err := acc.Alloc(n + 1)
				if err != nil {
					t.Fatal(err)
				}
				for name, err := range map[string]error{
					"Add":          acc.Add(aT, bT, other),
					"ReLU":         acc.ReLU(aT, other),
					"ReLUBackprop": acc.ReLUBackprop(aT, djdyT, other),
					"AddInto":      acc.AddInto(other, aT),
					"Copy":         acc.Copy(other, aT),
				} {
					if err == nil {
						t.Errorf("%s with mismatched shapes: got nil error", name)
					}
				}
			})
		}
	}
}

func TestCrossEntropyGradient(t *testing.T) {
	const batchSize, numClasses = 37, 10
	r := rand.New(rand.NewSource(4))
	a := randAF32(r, batchSize, numClasses)
	for i := range a.V {
		a.V[i] *= 20 // Wide enough logits to exercise the clamping.
	}
	y := array.MakeAF32(batchSize)
	for i := range y.V {
		y.V[i] = float32(r.Intn(numClasses))
	}
	want := array.MakeAF32(batchSize, numClasses)
	SparseCategoricalCrossEntropyLossGradient(y, a, want)

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			djdaT := up(t, acc, filled(42, batchSize, numClasses))
			if err := acc.SparseCategoricalCrossEntropyLossGradient(up(t, acc, y), up(t, acc, a), djdaT); err != nil {
				t.Fatalf("SparseCategoricalCrossEntropyLossGradient: %v", err)
			}
			got := down(t, acc, djdaT)
			for i := range want.V {
				if math.Abs(float64(got.V[i]-want.V[i])) > 1e-6 {
					t.Fatalf("djda.V[%d] = %v, want %v", i, got.V[i], want.V[i])
				}
			}
		})
	}
}

func TestAdamUpdate(t *testing.T) {
	const n = 1001
	const alphaT, beta1, beta2, epsilon = 0.01, 0.9, 0.999, 1e-7
	r := rand.New(rand.NewSource(5))
	p, g, m := randAF32(r, n), randAF32(r, n), randAF32(r, n)
	v := randAF32(r, n)
	for i := range v.V {
		v.V[i] = math32Abs(v.V[i])
	}

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			pT, gT, mT, vT := up(t, acc, p), up(t, acc, g), up(t, acc, m), up(t, acc, v)
			// Two steps, so the second sees the first's moment updates.
			for step := range 2 {
				if err := acc.AdamUpdate(pT, gT, mT, vT, alphaT*float32(step+1), beta1, beta2, epsilon); err != nil {
					t.Fatalf("AdamUpdate: %v", err)
				}
			}
			gotP, gotM, gotV := down(t, acc, pT), down(t, acc, mT), down(t, acc, vT)
			for i := range n {
				pi, mi, vi := float64(p.V[i]), float64(m.V[i]), float64(v.V[i])
				gi := float64(g.V[i])
				for step := range 2 {
					mi = beta1*mi + (1-beta1)*gi
					vi = beta2*vi + (1-beta2)*gi*gi
					pi -= alphaT * float64(step+1) * mi / (math.Sqrt(vi) + epsilon)
				}
				for _, c := range []struct {
					name      string
					got, want float64
				}{{"p", float64(gotP.V[i]), pi}, {"m", float64(gotM.V[i]), mi}, {"v", float64(gotV.V[i]), vi}} {
					if math.Abs(c.got-c.want) > 1e-5*(1+math.Abs(c.want)) {
						t.Fatalf("%s.V[%d] = %v, want %v", c.name, i, c.got, c.want)
					}
				}
			}
		})
	}
}

func math32Abs(v float32) float32 {
	return float32(math.Abs(float64(v)))
}

// TestTensorLifecycle checks allocation, upload and download, and the errors
// for misused tensors.
func TestTensorLifecycle(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			tt, err := acc.Alloc(2, 3)
			if err != nil {
				t.Fatalf("Alloc: %v", err)
			}
			if !slices.Equal(tt.Shape(), []int{2, 3}) {
				t.Errorf("Shape() = %v, want [2 3]", tt.Shape())
			}
			for i, v := range down(t, acc, tt).V {
				if v != 0 {
					t.Fatalf("freshly allocated V[%d] = %v, want 0", i, v)
				}
			}

			a := &array.AF32{V: []float32{1, 2, 3, 4, 5, 6}, Shape: []int{2, 3}}
			if err := acc.Upload(tt, a); err != nil {
				t.Fatalf("Upload: %v", err)
			}
			a.V[0] = 99 // Upload must have copied.
			if got := down(t, acc, tt); !slices.Equal(got.V, []float32{1, 2, 3, 4, 5, 6}) {
				t.Errorf("round trip = %v, want [1 2 3 4 5 6]", got.V)
			}

			if err := acc.Upload(tt, array.MakeAF32(3, 2)); err == nil {
				t.Errorf("Upload with mismatched shape: got nil error")
			}
			if err := acc.Download(array.MakeAF32(6), tt); err == nil {
				t.Errorf("Download with mismatched shape: got nil error")
			}
			if _, err := acc.Alloc(2, -1); err == nil {
				t.Errorf("Alloc with negative dimension: got nil error")
			}

			empty, err := acc.Alloc(0, 5)
			if err != nil {
				t.Fatalf("Alloc of empty tensor: %v", err)
			}
			if err := acc.Zero(empty); err != nil {
				t.Errorf("Zero of empty tensor: %v", err)
			}

			acc.Free(tt)
			if err := acc.Zero(tt); err == nil {
				t.Errorf("Zero of freed tensor: got nil error")
			}
		})
	}

	// Tensors from one accelerator can't be used with another.
	accs := testAccelerators(t)
	if wacc, ok := accs["wgpu"]; ok {
		simdT, _ := accs["simd"].Alloc(3)
		wT, _ := wacc.Alloc(3)
		if err := wacc.Add(simdT, wT, wT); err == nil {
			t.Errorf("wgpu Add with a simd tensor: got nil error")
		}
		if err := accs["simd"].Zero(wT); err == nil {
			t.Errorf("simd Zero of a wgpu tensor: got nil error")
		}
	}
}
