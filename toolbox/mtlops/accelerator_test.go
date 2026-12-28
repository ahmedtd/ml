//go:build darwin && arm64

package mtlops

import (
	"errors"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// newTestAccelerator returns an Accelerator on the default device,
// skipping the test if there's no Metal device.
func newTestAccelerator(t testing.TB) *Accelerator {
	t.Helper()
	acc, err := NewAccelerator(nil)
	if errors.Is(err, ErrNoDevice) {
		t.Skipf("No Metal device: %v", err)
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

// TestDenseCoopFormats checks the tensor-op Dense with w in each format:
// read in its own format, it should give exactly what converting w first
// does (but for F16, which matmul2d multiplies without rounding it to
// bfloat16), and be close to SIMD's float32 result.
func TestDenseCoopFormats(t *testing.T) {
	acc := newTestAccelerator(t)
	if !acc.SetBF16(true) {
		t.Skip("no cooperative matrices")
	}
	defer acc.SetBF16(false)
	var simd simdops.Accelerator
	r := rand.New(rand.NewSource(4))
	const I, O = 256, 96
	bits := make([]uint8, O*I)
	for i := range bits {
		bits[i] = uint8(r.Intn(2)<<7 | r.Intn(0x48)) // up to 4
	}
	scales := make([]float32, (O+1)/2*I/128)
	for i := range scales {
		scales[i] = 0.3 + r.Float32()
	}
	packed := make([]byte, O*I/128*132)
	array.PackF8B128(packed, bits, scales, O, I, 2)
	// Up to 4, as float16 and as bfloat16.
	f16, bf16 := make([]uint16, O*I), make([]uint16, O*I)
	for i := range f16 {
		f16[i] = uint16(r.Intn(2)<<15 | r.Intn(0x4400))
		bf16[i] = uint16(r.Intn(2)<<15 | r.Intn(0x4080))
	}
	for _, dtype := range []tensor.DType{tensor.BF16, tensor.F16, tensor.F8E4M3, tensor.F8B128} {
		wa := array.MakeAF32(O, I)
		var w tensor.Tensor
		var err error
		switch dtype {
		case tensor.BF16, tensor.F16:
			half := f16
			if dtype == tensor.BF16 {
				half = bf16
				array.BF16ToF32(wa.V, half)
			} else {
				array.F16ToF32(wa.V, half)
			}
			if w, err = acc.Alloc16(dtype, O, I); err == nil {
				err = acc.Upload16(w, half)
			}
		case tensor.F8E4M3:
			array.F8E4M3ToF32(wa.V, bits)
			if w, err = acc.Alloc8(O, I); err == nil {
				err = acc.Upload8(w, bits)
			}
		default:
			array.DecodeF8B128(wa.V, packed)
			if w, err = acc.AllocQuant(dtype, O, I); err == nil {
				err = acc.UploadQuant(w, packed)
			}
		}
		if err != nil {
			t.Fatal(err)
		}
		for _, rows := range []int{20, 300} {
			x, b := randAF32(r, rows, I), randAF32(r, O)
			want := upload(t, simd, array.MakeAF32(rows, O))
			if err := simd.Dense(upload(t, simd, wa), upload(t, simd, x), upload(t, simd, b), want); err != nil {
				t.Fatal(err)
			}
			run := func() []float32 {
				y := upload(t, acc, array.MakeAF32(rows, O))
				if err := acc.Dense(w, upload(t, acc, x), upload(t, acc, b), y); err != nil {
					t.Fatal(err)
				}
				return download(t, acc, y).V
			}
			fused := run()
			saved := denseFusedMaxRows
			denseFusedMaxRows = [len(denseFormats)]int{math.MaxInt}
			first := run()
			denseFusedMaxRows = saved
			if d := maxDiff(fused, first); d != 0 && dtype != tensor.F16 {
				t.Errorf("%v, %d rows: converting w in the kernel differs by %g from converting it first", dtype, rows, d)
			}
			// x is rounded to bfloat16, which errs by up to 2^-9 of each
			// product, but mostly cancels out.
			wantV := download(t, simd, want).V
			if d, m := maxDiff(fused, wantV), maxDiff(wantV, make([]float32, len(wantV))); d > m*0x1p-8 {
				t.Errorf("%v, %d rows: max difference from SIMD %g, of values up to %g", dtype, rows, d, m)
			}
		}
	}
}
