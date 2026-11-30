package wgpuops

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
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

func randAF32(r *rand.Rand, shape ...int) *array.AF32 {
	t := array.MakeAF32(shape...)
	for i := range t.V {
		t.V[i] = r.Float32()*2 - 1
	}
	return t
}

// checkDense compares a against a float64 reference of x * transpose(w) + b.
// The GPU accumulates in float32 in a different order than the reference, so
// allow error proportional to the sum of absolute values of the terms.
func checkDense(t *testing.T, w, x, b, a *array.AF32) {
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
			a := array.MakeAF32(batchSize, outputSize)

			if err := acc.Dense(w, x, b, a); err != nil {
				t.Fatalf("Dense: %v", err)
			}
			checkDense(t, w, x, b, a)
		})
	}
}

func TestDenseShapeErrors(t *testing.T) {
	acc := newTestAccelerator(t)

	w := array.MakeAF32(3, 4)
	x := array.MakeAF32(2, 4)
	b := array.MakeAF32(3)
	a := array.MakeAF32(2, 3)

	if err := acc.Dense(w, x, b, a); err != nil {
		t.Fatalf("Dense with valid shapes: %v", err)
	}
	if err := acc.Dense(w, array.MakeAF32(2, 5), b, a); err == nil {
		t.Errorf("Dense with bad x shape: got nil error")
	}
	if err := acc.Dense(w, x, array.MakeAF32(4), a); err == nil {
		t.Errorf("Dense with bad b shape: got nil error")
	}
	if err := acc.Dense(w, x, b, array.MakeAF32(3, 2)); err == nil {
		t.Errorf("Dense with bad a shape: got nil error")
	}
	if err := acc.Dense(array.MakeAF32(12), x, b, a); err == nil {
		t.Errorf("Dense with rank-1 w: got nil error")
	}
}

// transposeAF32 returns a transposed copy of the rank-2 tensor t.
func transposeAF32(t *array.AF32) *array.AF32 {
	out := array.MakeAF32(t.Shape[1], t.Shape[0])
	array.AF32Transpose(t, out)
	return out
}

// checkClose compares got against want64, a float64 reference, with tolerance
// proportional to absSum64, the sum of absolute values of the terms that went
// into each element.
func checkClose(t *testing.T, name string, got *array.AF32, want64, absSum64 []float64) {
	t.Helper()
	for i := range want64 {
		if math.Abs(float64(got.V[i])-want64[i]) > 1e-5*absSum64[i]+1e-6 {
			t.Fatalf("%s.V[%d] = %v, want %v", name, i, got.V[i], want64[i])
		}
	}
}

// backpropCases are (batchSize, inputSize, outputSize).
var backpropCases = [][3]int{
	{1, 1, 1},
	{3, 5, 7},
	{16, 16, 16},
	{17, 33, 15},
	{64, 784, 128},
	{1000, 300, 10},
	{2, 10, 3000},
}

func TestBackprop(t *testing.T) {
	acc := newTestAccelerator(t)
	r := rand.New(rand.NewPCG(9, 10))

	for _, c := range backpropCases {
		batchSize, inputSize, outputSize := c[0], c[1], c[2]
		t.Run(fmt.Sprintf("b%d_in%d_out%d", batchSize, inputSize, outputSize), func(t *testing.T) {
			x := randAF32(r, batchSize, inputSize)
			w := randAF32(r, outputSize, inputSize)
			djda := randAF32(r, batchSize, outputSize)
			dadz := randAF32(r, batchSize, outputSize)
			xT, wT := transposeAF32(x), transposeAF32(w)
			djdaT, dadzT := transposeAF32(djda), transposeAF32(dadz)

			// djdw
			djdw := array.MakeAF32(outputSize, inputSize)
			if err := acc.BackpropDjdw(xT, djdaT, dadzT, djdw); err != nil {
				t.Fatalf("BackpropDjdw: %v", err)
			}
			want := make([]float64, outputSize*inputSize)
			absSum := make([]float64, outputSize*inputSize)
			for i := range outputSize {
				for j := range inputSize {
					for k := range batchSize {
						p := float64(djda.At2(k, i)) * float64(dadz.At2(k, i)) * float64(x.At2(k, j))
						want[i*inputSize+j] += p
						absSum[i*inputSize+j] += math.Abs(p)
					}
				}
			}
			checkClose(t, "djdw", djdw, want, absSum)

			// djdb, in both accepted shapes.
			for _, djdb := range []*array.AF32{array.MakeAF32(outputSize), array.MakeAF32(outputSize, 1)} {
				if err := acc.BackpropDjdb(djdaT, dadzT, djdb); err != nil {
					t.Fatalf("BackpropDjdb: %v", err)
				}
				want := make([]float64, outputSize)
				absSum := make([]float64, outputSize)
				for i := range outputSize {
					for k := range batchSize {
						p := float64(djda.At2(k, i)) * float64(dadz.At2(k, i))
						want[i] += p
						absSum[i] += math.Abs(p)
					}
				}
				checkClose(t, "djdb", djdb, want, absSum)
			}

			// djdx
			djdx := array.MakeAF32(batchSize, inputSize)
			if err := acc.BackpropDjdx(djda, dadz, wT, djdx); err != nil {
				t.Fatalf("BackpropDjdx: %v", err)
			}
			want = make([]float64, batchSize*inputSize)
			absSum = make([]float64, batchSize*inputSize)
			for k := range batchSize {
				for j := range inputSize {
					for i := range outputSize {
						p := float64(djda.At2(k, i)) * float64(dadz.At2(k, i)) * float64(w.At2(i, j))
						want[k*inputSize+j] += p
						absSum[k*inputSize+j] += math.Abs(p)
					}
				}
			}
			checkClose(t, "djdx", djdx, want, absSum)
		})
	}
}

// TestBackpropMatchesSIMD checks that the GPU ops agree with the CPU
// implementations in simdops when called with identical arguments.
func TestBackpropMatchesSIMD(t *testing.T) {
	acc := newTestAccelerator(t)
	r := rand.New(rand.NewPCG(11, 12))

	batchSize, inputSize, outputSize := 32, 50, 20
	var cpu simdops.Accelerator

	x := randAF32(r, batchSize, inputSize)
	w := randAF32(r, outputSize, inputSize)
	djda := randAF32(r, batchSize, outputSize)
	dadz := randAF32(r, batchSize, outputSize)
	xT, wT := transposeAF32(x), transposeAF32(w)
	djdaT, dadzT := transposeAF32(djda), transposeAF32(dadz)

	compare := func(name string, gpu, cpu *array.AF32) {
		t.Helper()
		for i := range cpu.V {
			if math.Abs(float64(gpu.V[i]-cpu.V[i])) > 1e-4 {
				t.Fatalf("%s.V[%d]: gpu %v, cpu %v", name, i, gpu.V[i], cpu.V[i])
			}
		}
	}

	gpuDjdw, cpuDjdw := array.MakeAF32(outputSize, inputSize), array.MakeAF32(outputSize, inputSize)
	if err := acc.BackpropDjdw(xT, djdaT, dadzT, gpuDjdw); err != nil {
		t.Fatalf("BackpropDjdw: %v", err)
	}
	if err := cpu.BackpropDjdw(xT, djdaT, dadzT, cpuDjdw); err != nil {
		t.Fatalf("simdops.BackpropDjdw: %v", err)
	}
	compare("djdw", gpuDjdw, cpuDjdw)

	gpuDjdb, cpuDjdb := array.MakeAF32(outputSize, 1), array.MakeAF32(outputSize, 1)
	if err := acc.BackpropDjdb(djdaT, dadzT, gpuDjdb); err != nil {
		t.Fatalf("BackpropDjdb: %v", err)
	}
	if err := cpu.BackpropDjdb(djdaT, dadzT, cpuDjdb); err != nil {
		t.Fatalf("simdops.BackpropDjdb: %v", err)
	}
	compare("djdb", gpuDjdb, cpuDjdb)

	gpuDjdx, cpuDjdx := array.MakeAF32(batchSize, inputSize), array.MakeAF32(batchSize, inputSize)
	if err := acc.BackpropDjdx(djda, dadz, wT, gpuDjdx); err != nil {
		t.Fatalf("BackpropDjdx: %v", err)
	}
	if err := cpu.BackpropDjdx(djda, dadz, wT, cpuDjdx); err != nil {
		t.Fatalf("simdops.BackpropDjdx: %v", err)
	}
	compare("djdx", gpuDjdx, cpuDjdx)
}

func TestBackpropShapeErrors(t *testing.T) {
	acc := newTestAccelerator(t)

	// batchSize=2, inputSize=4, outputSize=3
	xT := array.MakeAF32(4, 2)
	djdaT := array.MakeAF32(3, 2)
	dadzT := array.MakeAF32(3, 2)
	djda := array.MakeAF32(2, 3)
	dadz := array.MakeAF32(2, 3)
	wT := array.MakeAF32(4, 3)

	if err := acc.BackpropDjdw(xT, djdaT, dadzT, array.MakeAF32(4, 3)); err == nil {
		t.Errorf("BackpropDjdw with bad djdw shape: got nil error")
	}
	if err := acc.BackpropDjdw(xT, djdaT, array.MakeAF32(2, 3), array.MakeAF32(3, 4)); err == nil {
		t.Errorf("BackpropDjdw with bad dadzT shape: got nil error")
	}
	if err := acc.BackpropDjdb(djdaT, dadzT, array.MakeAF32(2)); err == nil {
		t.Errorf("BackpropDjdb with bad djdb shape: got nil error")
	}
	if err := acc.BackpropDjdb(djdaT, dadzT, array.MakeAF32(1, 3)); err == nil {
		t.Errorf("BackpropDjdb with djdb shape [1 3]: got nil error")
	}
	if err := acc.BackpropDjdx(djda, dadz, array.MakeAF32(3, 4), array.MakeAF32(2, 4)); err == nil {
		t.Errorf("BackpropDjdx with bad wT shape: got nil error")
	}
	if err := acc.BackpropDjdx(djda, dadz, wT, array.MakeAF32(2, 3)); err == nil {
		t.Errorf("BackpropDjdx with bad djdx shape: got nil error")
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
	a := array.MakeAF32(18, 20)
	if err := acc.Dense(w, x, b, a); err != nil {
		t.Fatalf("Dense: %v", err)
	}
	checkDense(t, w, x, b, a)

	// Backprop ops: compare against the CPU implementations.
	var cpu simdops.Accelerator
	djda, dadz := randAF32(r, 18, 20), randAF32(r, 18, 20)
	xT, wT := transposeAF32(x), transposeAF32(w)
	djdaT, dadzT := transposeAF32(djda), transposeAF32(dadz)
	for _, c := range []struct {
		name     string
		out, ref *array.AF32
		gpu      func(out *array.AF32) error
		cpu      func(out *array.AF32) error
	}{
		{"djdw", array.MakeAF32(20, 30), array.MakeAF32(20, 30),
			func(o *array.AF32) error { return acc.BackpropDjdw(xT, djdaT, dadzT, o) },
			func(o *array.AF32) error { return cpu.BackpropDjdw(xT, djdaT, dadzT, o) }},
		{"djdb", array.MakeAF32(20, 1), array.MakeAF32(20, 1),
			func(o *array.AF32) error { return acc.BackpropDjdb(djdaT, dadzT, o) },
			func(o *array.AF32) error { return cpu.BackpropDjdb(djdaT, dadzT, o) }},
		{"djdx", array.MakeAF32(18, 30), array.MakeAF32(18, 30),
			func(o *array.AF32) error { return acc.BackpropDjdx(djda, dadz, wT, o) },
			func(o *array.AF32) error { return cpu.BackpropDjdx(djda, dadz, wT, o) }},
	} {
		if err := c.gpu(c.out); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if err := c.cpu(c.ref); err != nil {
			t.Fatalf("simdops %s: %v", c.name, err)
		}
		for i := range c.ref.V {
			if math.Abs(float64(c.out.V[i]-c.ref.V[i])) > 1e-4 {
				t.Fatalf("%s.V[%d]: gpu %v, cpu %v", c.name, i, c.out.V[i], c.ref.V[i])
			}
		}
	}

	z := &array.AF32{V: []float32{1, -2, 3, -4}, Shape: []int{2, 2}}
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
