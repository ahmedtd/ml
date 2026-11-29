package wgpuops

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/gogpu/wgpu"
)

func newTestAccelerator(t *testing.T) *Accelerator {
	t.Helper()
	acc, err := NewAccelerator(nil)
	if err != nil {
		t.Skipf("No GPU adapter available: %v", err)
	}
	t.Cleanup(acc.Close)
	t.Logf("Using adapter: %+v", acc.AdapterInfo())
	return acc
}

func randAF32(r *rand.Rand, shape ...int) *toolbox.AF32 {
	t := toolbox.MakeAF32(shape...)
	for i := range t.V {
		t.V[i] = r.Float32()*2 - 1
	}
	return t
}

// checkDense compares a against a float64 reference of x * transpose(w) + b.
// The GPU accumulates in float32 in a different order than the reference, so
// allow error proportional to the sum of absolute values of the terms.
func checkDense(t *testing.T, w, x, b, a *toolbox.AF32) {
	t.Helper()
	outputSize, inputSize := w.Shape[0], w.Shape[1]
	batchSize := x.Shape[0]
	for k := range batchSize {
		for i := range outputSize {
			want := float64(b.At1(i))
			absSum := math.Abs(want)
			for j := range inputSize {
				p := float64(w.At2(i, j)) * float64(x.At2(k, j))
				want += p
				absSum += math.Abs(p)
			}
			got := a.At2(k, i)
			if math.Abs(float64(got)-want) > 1e-5*absSum+1e-6 {
				t.Fatalf("a[%d, %d] = %v, want %v", k, i, got, want)
			}
		}
	}
}

func TestDense(t *testing.T) {
	acc := newTestAccelerator(t)
	r := rand.New(rand.NewPCG(1, 2))

	// (batchSize, inputSize, outputSize).  Covers sizes smaller than, equal
	// to, and not a multiple of the 16x16 tile.
	cases := [][3]int{
		{1, 1, 1},
		{1, 784, 10},
		{3, 5, 7},
		{16, 16, 16},
		{17, 33, 15},
		{64, 784, 128},
		{100, 128, 10},
		{1000, 300, 257},
	}

	for _, c := range cases {
		batchSize, inputSize, outputSize := c[0], c[1], c[2]
		t.Run(fmt.Sprintf("b%d_in%d_out%d", batchSize, inputSize, outputSize), func(t *testing.T) {
			w := randAF32(r, outputSize, inputSize)
			x := randAF32(r, batchSize, inputSize)
			b := randAF32(r, outputSize)
			a := toolbox.MakeAF32(batchSize, outputSize)

			if err := acc.Dense(w, x, b, a); err != nil {
				t.Fatalf("Dense: %v", err)
			}
			checkDense(t, w, x, b, a)
		})
	}
}

func TestDenseShapeErrors(t *testing.T) {
	acc := newTestAccelerator(t)

	w := toolbox.MakeAF32(3, 4)
	x := toolbox.MakeAF32(2, 4)
	b := toolbox.MakeAF32(3)
	a := toolbox.MakeAF32(2, 3)

	if err := acc.Dense(w, x, b, a); err != nil {
		t.Fatalf("Dense with valid shapes: %v", err)
	}
	if err := acc.Dense(w, toolbox.MakeAF32(2, 5), b, a); err == nil {
		t.Errorf("Dense with bad x shape: got nil error")
	}
	if err := acc.Dense(w, x, toolbox.MakeAF32(4), a); err == nil {
		t.Errorf("Dense with bad b shape: got nil error")
	}
	if err := acc.Dense(w, x, b, toolbox.MakeAF32(3, 2)); err == nil {
		t.Errorf("Dense with bad a shape: got nil error")
	}
	if err := acc.Dense(toolbox.MakeAF32(12), x, b, a); err == nil {
		t.Errorf("Dense with rank-1 w: got nil error")
	}
}

func TestReLUActivation(t *testing.T) {
	acc := newTestAccelerator(t)
	r := rand.New(rand.NewPCG(5, 6))

	shapes := [][]int{
		{1},
		{7},
		{256},
		{257},
		{3, 5},
		{64, 128},
		{2, 3, 4},
		{1_000_003},
	}

	for _, shape := range shapes {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			z := randAF32(r, shape...)
			want := make([]float32, len(z.V))
			for i, v := range z.V {
				want[i] = max(v, 0)
			}

			if err := acc.ReLUActivation(z); err != nil {
				t.Fatalf("ReLUActivation: %v", err)
			}
			for i := range z.V {
				if z.V[i] != want[i] {
					t.Fatalf("z.V[%d] = %v, want %v", i, z.V[i], want[i])
				}
			}
		})
	}
}

// TestSoftwareFallback runs each operation on the pure-Go software backend,
// which is always available.
func TestSoftwareFallback(t *testing.T) {
	acc, err := NewAccelerator(&Options{
		Adapter: &wgpu.RequestAdapterOptions{ForceFallbackAdapter: true},
	})
	if err != nil {
		t.Skipf("Software adapter unavailable: %v", err)
	}
	defer acc.Close()

	r := rand.New(rand.NewPCG(7, 8))
	w := randAF32(r, 20, 30)
	x := randAF32(r, 18, 30)
	b := randAF32(r, 20)
	a := toolbox.MakeAF32(18, 20)
	if err := acc.Dense(w, x, b, a); err != nil {
		t.Fatalf("Dense: %v", err)
	}
	checkDense(t, w, x, b, a)

	z := &toolbox.AF32{V: []float32{1, -2, 3, -4}, Shape: []int{2, 2}}
	if err := acc.ReLUActivation(z); err != nil {
		t.Fatalf("ReLUActivation: %v", err)
	}
	want := []float32{1, 0, 3, 0}
	for i := range want {
		if z.V[i] != want[i] {
			t.Errorf("ReLUActivation = %v, want %v", z.V, want)
			break
		}
	}
}
