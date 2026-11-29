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

// transposeAF32 returns a transposed copy of the rank-2 tensor t.
func transposeAF32(t *toolbox.AF32) *toolbox.AF32 {
	out := toolbox.MakeAF32(t.Shape[1], t.Shape[0])
	toolbox.AF32Transpose(t, out)
	return out
}

// checkClose compares got against want64, a float64 reference, with tolerance
// proportional to absSum64, the sum of absolute values of the terms that went
// into each element.
func checkClose(t *testing.T, name string, got *toolbox.AF32, want64, absSum64 []float64) {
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
			djdw := toolbox.MakeAF32(outputSize, inputSize)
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
			for _, djdb := range []*toolbox.AF32{toolbox.MakeAF32(outputSize), toolbox.MakeAF32(outputSize, 1)} {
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
			djdx := toolbox.MakeAF32(batchSize, inputSize)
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

// TestBackpropMatchesLayer checks that the GPU ops agree with the CPU
// implementations in toolbox.Layer when called with identical arguments.
func TestBackpropMatchesLayer(t *testing.T) {
	acc := newTestAccelerator(t)
	r := rand.New(rand.NewPCG(11, 12))

	batchSize, inputSize, outputSize := 32, 50, 20
	lay := &toolbox.Layer{InputSize: inputSize, OutputSize: outputSize}

	x := randAF32(r, batchSize, inputSize)
	w := randAF32(r, outputSize, inputSize)
	djda := randAF32(r, batchSize, outputSize)
	dadz := randAF32(r, batchSize, outputSize)
	xT, wT := transposeAF32(x), transposeAF32(w)
	djdaT, dadzT := transposeAF32(djda), transposeAF32(dadz)

	compare := func(name string, gpu, cpu *toolbox.AF32) {
		t.Helper()
		for i := range cpu.V {
			if math.Abs(float64(gpu.V[i]-cpu.V[i])) > 1e-4 {
				t.Fatalf("%s.V[%d]: gpu %v, cpu %v", name, i, gpu.V[i], cpu.V[i])
			}
		}
	}

	gpuDjdw, cpuDjdw := toolbox.MakeAF32(outputSize, inputSize), toolbox.MakeAF32(outputSize, inputSize)
	if err := acc.BackpropDjdw(xT, djdaT, dadzT, gpuDjdw); err != nil {
		t.Fatalf("BackpropDjdw: %v", err)
	}
	lay.BackpropDjdw(xT, djdaT, dadzT, cpuDjdw)
	compare("djdw", gpuDjdw, cpuDjdw)

	gpuDjdb, cpuDjdb := toolbox.MakeAF32(outputSize, 1), toolbox.MakeAF32(outputSize, 1)
	if err := acc.BackpropDjdb(djdaT, dadzT, gpuDjdb); err != nil {
		t.Fatalf("BackpropDjdb: %v", err)
	}
	lay.BackpropDjdb(djdaT, dadzT, cpuDjdb)
	compare("djdb", gpuDjdb, cpuDjdb)

	gpuDjdx, cpuDjdx := toolbox.MakeAF32(batchSize, inputSize), toolbox.MakeAF32(batchSize, inputSize)
	if err := acc.BackpropDjdx(djda, dadz, wT, gpuDjdx); err != nil {
		t.Fatalf("BackpropDjdx: %v", err)
	}
	lay.BackpropDjdx(djda, dadz, wT, cpuDjdx)
	compare("djdx", gpuDjdx, cpuDjdx)
}

func TestBackpropShapeErrors(t *testing.T) {
	acc := newTestAccelerator(t)

	// batchSize=2, inputSize=4, outputSize=3
	xT := toolbox.MakeAF32(4, 2)
	djdaT := toolbox.MakeAF32(3, 2)
	dadzT := toolbox.MakeAF32(3, 2)
	djda := toolbox.MakeAF32(2, 3)
	dadz := toolbox.MakeAF32(2, 3)
	wT := toolbox.MakeAF32(4, 3)

	if err := acc.BackpropDjdw(xT, djdaT, dadzT, toolbox.MakeAF32(4, 3)); err == nil {
		t.Errorf("BackpropDjdw with bad djdw shape: got nil error")
	}
	if err := acc.BackpropDjdw(xT, djdaT, toolbox.MakeAF32(2, 3), toolbox.MakeAF32(3, 4)); err == nil {
		t.Errorf("BackpropDjdw with bad dadzT shape: got nil error")
	}
	if err := acc.BackpropDjdb(djdaT, dadzT, toolbox.MakeAF32(2)); err == nil {
		t.Errorf("BackpropDjdb with bad djdb shape: got nil error")
	}
	if err := acc.BackpropDjdb(djdaT, dadzT, toolbox.MakeAF32(1, 3)); err == nil {
		t.Errorf("BackpropDjdb with djdb shape [1 3]: got nil error")
	}
	if err := acc.BackpropDjdx(djda, dadz, toolbox.MakeAF32(3, 4), toolbox.MakeAF32(2, 4)); err == nil {
		t.Errorf("BackpropDjdx with bad wT shape: got nil error")
	}
	if err := acc.BackpropDjdx(djda, dadz, wT, toolbox.MakeAF32(2, 3)); err == nil {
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
	a := toolbox.MakeAF32(18, 20)
	if err := acc.Dense(w, x, b, a); err != nil {
		t.Fatalf("Dense: %v", err)
	}
	checkDense(t, w, x, b, a)

	// Backprop ops: compare against the CPU implementations.
	lay := &toolbox.Layer{InputSize: 30, OutputSize: 20}
	djda, dadz := randAF32(r, 18, 20), randAF32(r, 18, 20)
	xT, wT := transposeAF32(x), transposeAF32(w)
	djdaT, dadzT := transposeAF32(djda), transposeAF32(dadz)
	for _, c := range []struct {
		name     string
		out, ref *toolbox.AF32
		gpu      func(out *toolbox.AF32) error
		cpu      func(out *toolbox.AF32)
	}{
		{"djdw", toolbox.MakeAF32(20, 30), toolbox.MakeAF32(20, 30),
			func(o *toolbox.AF32) error { return acc.BackpropDjdw(xT, djdaT, dadzT, o) },
			func(o *toolbox.AF32) { lay.BackpropDjdw(xT, djdaT, dadzT, o) }},
		{"djdb", toolbox.MakeAF32(20, 1), toolbox.MakeAF32(20, 1),
			func(o *toolbox.AF32) error { return acc.BackpropDjdb(djdaT, dadzT, o) },
			func(o *toolbox.AF32) { lay.BackpropDjdb(djdaT, dadzT, o) }},
		{"djdx", toolbox.MakeAF32(18, 30), toolbox.MakeAF32(18, 30),
			func(o *toolbox.AF32) error { return acc.BackpropDjdx(djda, dadz, wT, o) },
			func(o *toolbox.AF32) { lay.BackpropDjdx(djda, dadz, wT, o) }},
	} {
		if err := c.gpu(c.out); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		c.cpu(c.ref)
		for i := range c.ref.V {
			if math.Abs(float64(c.out.V[i]-c.ref.V[i])) > 1e-4 {
				t.Fatalf("%s.V[%d]: gpu %v, cpu %v", c.name, i, c.out.V[i], c.ref.V[i])
			}
		}
	}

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
