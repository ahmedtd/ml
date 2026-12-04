package wgpuops

// Most operations are tested against float64 references, on both this
// accelerator and simdops, by the conformance tests in package toolbox.  The
// tests here cover what is specific to the GPU implementation: command
// batching, caching, dispatch limits, and backends.

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/gogpu/wgpu"
)

func newTestAccelerator(t *testing.T) *Accelerator {
	t.Helper()
	acc, err := NewAccelerator(nil)
	if errors.Is(err, ErrNoAdapter) {
		t.Skipf("No GPU adapter available: %v", err)
	}
	if err != nil {
		t.Fatalf("NewAccelerator: %v", err)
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

// accTester wraps an accelerator (either kind) with test helpers.
type accTester struct {
	t   *testing.T
	acc toolbox.Accelerator
}

// up allocates a tensor holding a copy of a.
func (at accTester) up(a *array.AF32) tensor.Tensor {
	at.t.Helper()
	tt, err := at.acc.Alloc(a.Shape...)
	if err != nil {
		at.t.Fatalf("Alloc(%v): %v", a.Shape, err)
	}
	if err := at.acc.Upload(tt, a); err != nil {
		at.t.Fatalf("Upload: %v", err)
	}
	return tt
}

// zeros allocates a zero-filled tensor.
func (at accTester) zeros(shape ...int) tensor.Tensor {
	at.t.Helper()
	tt, err := at.acc.Alloc(shape...)
	if err != nil {
		at.t.Fatalf("Alloc(%v): %v", shape, err)
	}
	return tt
}

// down downloads tt.
func (at accTester) down(tt tensor.Tensor) *array.AF32 {
	at.t.Helper()
	a := &array.AF32{V: make([]float32, tensor.Size(tt.Shape())), Shape: slices.Clone(tt.Shape())}
	if err := at.acc.Download(a, tt); err != nil {
		at.t.Fatalf("Download: %v", err)
	}
	return a
}

func compare(t *testing.T, name string, gpu, cpu *array.AF32, tol float64) {
	t.Helper()
	for i := range cpu.V {
		if math.Abs(float64(gpu.V[i]-cpu.V[i])) > tol {
			t.Fatalf("%s.V[%d]: gpu %v, cpu %v", name, i, gpu.V[i], cpu.V[i])
		}
	}
}

// TestUploadOrdering checks that operations queued before an Upload see the
// tensor's old contents, even though they haven't been submitted when the
// Upload is requested.
func TestUploadOrdering(t *testing.T) {
	acc := newTestAccelerator(t)
	at := accTester{t, acc}

	ones := &array.AF32{V: []float32{1, 1, 1, 1}, Shape: []int{4}}
	twos := &array.AF32{V: []float32{2, 2, 2, 2}, Shape: []int{4}}
	x := at.up(ones)
	y1, y2 := at.zeros(4), at.zeros(4)

	if err := acc.Add(x, x, y1); err != nil { // Queued: y1 = 2.
		t.Fatal(err)
	}
	if err := acc.Upload(x, twos); err != nil {
		t.Fatal(err)
	}
	if err := acc.Add(x, x, y2); err != nil { // Queued: y2 = 4.
		t.Fatal(err)
	}
	if got := at.down(y1).V; !slices.Equal(got, []float32{2, 2, 2, 2}) {
		t.Errorf("op queued before Upload saw %v, want [2 2 2 2]", got)
	}
	if got := at.down(y2).V; !slices.Equal(got, []float32{4, 4, 4, 4}) {
		t.Errorf("op queued after Upload saw %v, want [4 4 4 4]", got)
	}
}

// TestDynamicParamsOrdering checks that rewriting Adam's params doesn't
// affect an earlier, still-queued AdamUpdate.
func TestDynamicParamsOrdering(t *testing.T) {
	acc := newTestAccelerator(t)
	at := accTester{t, acc}

	// With beta1 = beta2 = 0 and epsilon = 0, each step moves p by alphaT *
	// sign(g).
	p := at.up(&array.AF32{V: []float32{0}, Shape: []int{1}})
	g := at.up(&array.AF32{V: []float32{1}, Shape: []int{1}})
	m, v := at.zeros(1), at.zeros(1)
	if err := acc.AdamUpdate(p, g, m, v, 1, 0, 0, 0); err != nil {
		t.Fatal(err)
	}
	if err := acc.AdamUpdate(p, g, m, v, 10, 0, 0, 0); err != nil {
		t.Fatal(err)
	}
	if got := at.down(p).V[0]; got != -11 {
		t.Errorf("p after steps of 1 and 10 = %v, want -11", got)
	}
}

// TestCaching checks that repeating an operation reuses its cached GPU
// objects, and that freeing a tensor evicts the ones that refer to it.
func TestCaching(t *testing.T) {
	acc := newTestAccelerator(t)
	at := accTester{t, acc}
	r := rand.New(rand.NewPCG(1, 2))

	djdy := at.up(randAF32(r, 100000, 3)) // Big enough for a split sum.
	djdb := at.zeros(3)
	for range 3 {
		if err := acc.BackpropDjdb(djdy, djdb); err != nil {
			t.Fatal(err)
		}
	}
	// The partial sums kernel, its scratch buffer, and the reduction.
	if got := len(acc.cache); got != 3 {
		t.Errorf("after repeating one split sum, cache has %d entries, want 3", got)
	}

	acc.Free(djdb)
	if got := len(acc.cache); got != 0 {
		t.Errorf("after freeing its output, cache has %d entries, want 0", got)
	}
	if got := len(acc.idKeys); got != 0 {
		t.Errorf("after freeing its output, idKeys has %d entries, want 0", got)
	}
}

func TestAliasingRejected(t *testing.T) {
	acc := newTestAccelerator(t)
	at := accTester{t, acc}
	x := at.zeros(4)
	if err := acc.ReLU(x, x); err == nil {
		t.Errorf("ReLU in place: got nil error")
	}
	if err := acc.AddInto(x, x); err == nil {
		t.Errorf("AddInto(x, x): got nil error")
	}
	// Reading the same tensor twice is fine.
	if err := acc.Add(x, x, at.zeros(4)); err != nil {
		t.Errorf("Add(x, x, y): %v", err)
	}
}

// TestSoftwareFallback runs a training-shaped sequence of operations on the
// pure-Go software backend, which is always available, and compares against
// simdops.
func TestSoftwareFallback(t *testing.T) {
	acc, err := NewAccelerator(&Options{
		Adapter: &wgpu.RequestAdapterOptions{ForceFallbackAdapter: true},
	})
	if errors.Is(err, ErrNoAdapter) {
		t.Skipf("Software adapter unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("NewAccelerator: %v", err)
	}
	defer acc.Close()

	r := rand.New(rand.NewPCG(7, 8))
	w, x, b := randAF32(r, 20, 30), randAF32(r, 18, 30), randAF32(r, 20)
	djdy := randAF32(r, 18, 20)

	var cpu simdops.Accelerator
	for _, op := range []struct {
		name  string
		shape []int
		run   func(at accTester, out tensor.Tensor) error
	}{
		{"Dense", []int{18, 20}, func(at accTester, out tensor.Tensor) error {
			return at.acc.Dense(at.up(w), at.up(x), at.up(b), out)
		}},
		{"BackpropDjdw", []int{20, 30}, func(at accTester, out tensor.Tensor) error {
			return at.acc.BackpropDjdw(at.up(x), at.up(djdy), out)
		}},
		{"BackpropDjdb", []int{20}, func(at accTester, out tensor.Tensor) error {
			return at.acc.BackpropDjdb(at.up(djdy), out)
		}},
		{"ReLU", []int{18, 20}, func(at accTester, out tensor.Tensor) error {
			return at.acc.ReLU(at.up(djdy), out)
		}},
	} {
		gat, cat := accTester{t, acc}, accTester{t, cpu}
		gOut, cOut := gat.zeros(op.shape...), cat.zeros(op.shape...)
		if err := op.run(gat, gOut); err != nil {
			t.Fatalf("%s: %v", op.name, err)
		}
		if err := op.run(cat, cOut); err != nil {
			t.Fatalf("simdops %s: %v", op.name, err)
		}
		compare(t, op.name, gat.down(gOut), cat.down(cOut), 1e-4)
	}
}
