package vkops

import (
	"errors"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// newTestAccelerator returns an Accelerator on the device named by
// $VKOPS_TEST_DEVICE (any by default), skipping the test if there's none.
func newTestAccelerator(t testing.TB) *Accelerator {
	t.Helper()
	acc, err := NewAccelerator(&Options{Device: os.Getenv("VKOPS_TEST_DEVICE")})
	if errors.Is(err, ErrNoDevice) {
		t.Skipf("No Vulkan device: %v", err)
	}
	if err != nil {
		t.Fatalf("NewAccelerator: %v", err)
	}
	t.Cleanup(acc.Close)
	return acc
}

func randAF32(r *rand.Rand, shape ...int) *array.AF32 {
	a := array.MakeAF32(shape...)
	for i := range a.V {
		a.V[i] = r.Float32()*2 - 1
	}
	return a
}

func upload(t testing.TB, acc interface {
	Alloc(...int) (tensor.Tensor, error)
	Upload(tensor.Tensor, *array.AF32) error
}, a *array.AF32) tensor.Tensor {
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

func download(t testing.TB, acc interface {
	Download(*array.AF32, tensor.Tensor) error
}, tt tensor.Tensor) *array.AF32 {
	t.Helper()
	a := &array.AF32{V: make([]float32, tensor.Size(tt.Shape())), Shape: slices.Clone(tt.Shape())}
	if err := acc.Download(a, tt); err != nil {
		t.Fatalf("Download: %v", err)
	}
	return a
}

func maxDiff(a, b []float32) float64 {
	m := 0.0
	for i := range a {
		m = max(m, math.Abs(float64(a[i]-b[i])))
	}
	return m
}

func TestDeviceInfo(t *testing.T) {
	acc := newTestAccelerator(t)
	info := acc.DeviceInfo()
	t.Logf("%+v", info)
	if m, ok := acc.AvailableMemory(); ok {
		t.Logf("%d MiB available", m>>20)
	}
}

func TestUploadDownload(t *testing.T) {
	acc := newTestAccelerator(t)
	r := rand.New(rand.NewSource(1))
	for _, n := range []int{1, 3, 1000, 5 << 20, 20 << 20} {
		a := randAF32(r, n)
		got := download(t, acc, upload(t, acc, a))
		if !slices.Equal(got.V, a.V) {
			t.Errorf("n = %d: round trip changed the data", n)
		}
	}
}

func TestDenseMatchesSIMD(t *testing.T) {
	acc := newTestAccelerator(t)
	var simd simdops.Accelerator
	r := rand.New(rand.NewSource(2))
	for _, rows := range []int{1, 3, 7, 40, 300} {
		w, x, b := randAF32(r, 96, 160), randAF32(r, rows, 160), randAF32(r, 96)
		want := array.MakeAF32(rows, 96)
		var ts []tensor.Tensor
		for _, a := range []*array.AF32{w, x, b, want} {
			ts = append(ts, upload(t, simd, a))
		}
		if err := simd.Dense(ts[0], ts[1], ts[2], ts[3]); err != nil {
			t.Fatal(err)
		}
		var gs []tensor.Tensor
		for _, a := range []*array.AF32{w, x, b, want} {
			gs = append(gs, upload(t, acc, a))
		}
		if err := acc.Dense(gs[0], gs[1], gs[2], gs[3]); err != nil {
			t.Fatal(err)
		}
		if d := maxDiff(download(t, acc, gs[3]).V, download(t, simd, ts[3]).V); d > 1e-4 {
			t.Errorf("rows = %d: max difference %g", rows, d)
		}
	}
}

func TestAttentionMatchesSIMD(t *testing.T) {
	acc := newTestAccelerator(t)
	var simd simdops.Accelerator
	r := rand.New(rand.NewSource(3))
	q, k, v := randAF32(r, 4, 200, 64), randAF32(r, 4, 300, 64), randAF32(r, 4, 300, 64)
	run := func(a interface {
		Alloc(...int) (tensor.Tensor, error)
		Upload(tensor.Tensor, *array.AF32) error
		Download(*array.AF32, tensor.Tensor) error
		Attention(q, k, v, y tensor.Tensor, scale float32) error
	}) []float32 {
		y, err := a.Alloc(4, 200, 64)
		if err != nil {
			t.Fatal(err)
		}
		if err := a.Attention(upload(t, a, q), upload(t, a, k), upload(t, a, v), y, 0.125); err != nil {
			t.Fatal(err)
		}
		return download(t, a, y).V
	}
	if d := maxDiff(run(acc), run(simd)); d > 1e-4 {
		t.Errorf("max difference %g", d)
	}
	if acc.SetBF16(true) {
		if d := maxDiff(run(acc), run(simd)); d > 2e-2 {
			t.Errorf("bf16: max difference %g", d)
		}
		acc.SetBF16(false)
	}
}
