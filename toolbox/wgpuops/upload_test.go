package wgpuops

import (
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestStagedUploads covers uploads through the staging buffers: several
// stage-sized chunks, an odd number of 16-bit values, and ordering against
// commands recorded before the upload.
func TestStagedUploads(t *testing.T) {
	acc := newTestAccelerator(t)

	t.Run("F32 over several chunks", func(t *testing.T) {
		n := 2*stageSize/4 + 12345
		if uint64(n)*4 > acc.limits.MaxBufferSize {
			t.Skipf("the device's buffers are limited to %d bytes", acc.limits.MaxBufferSize)
		}
		src := array.MakeAF32(n)
		for i := range src.V {
			src.V[i] = float32(i)
		}
		x, err := acc.Alloc(n)
		if err != nil {
			t.Fatal(err)
		}
		defer acc.Free(x)
		if err := acc.Upload(x, src); err != nil {
			t.Fatal(err)
		}
		got := array.MakeAF32(n)
		if err := acc.Download(got, x); err != nil {
			t.Fatal(err)
		}
		if i := firstDiff(got.V, src.V); i >= 0 {
			t.Fatalf("element %d = %v, want %v", i, got.V[i], src.V[i])
		}
	})

	t.Run("odd 16-bit length", func(t *testing.T) {
		n := stagedMin + 1 // staged, and ending halfway through a word
		bits := make([]uint16, n)
		for i := range bits {
			bits[i] = uint16(0x3c00 + i%1000) // 1 and up, as F16
		}
		h, err := acc.Alloc16(tensor.F16, n)
		if err != nil {
			t.Fatal(err)
		}
		defer acc.Free(h)
		if err := acc.Upload16(h, bits); err != nil {
			t.Fatal(err)
		}
		got := array.MakeAF32(n)
		if err := acc.Download(got, h); err != nil {
			t.Fatal(err)
		}
		want := make([]float32, n)
		array.F16ToF32(want, bits)
		if i := firstDiff(got.V, want); i >= 0 {
			t.Fatalf("element %d = %v, want %v", i, got.V[i], want[i])
		}
	})

	t.Run("ordered after pending commands", func(t *testing.T) {
		n := stagedMin
		a, b := array.MakeAF32(n), array.MakeAF32(n)
		for i := range a.V {
			a.V[i], b.V[i] = float32(i), float32(-i)
		}
		x, _ := acc.Alloc(n)
		y, _ := acc.Alloc(n)
		z, _ := acc.Alloc(n)
		defer func() { acc.Free(x); acc.Free(y); acc.Free(z) }()
		if err := acc.Upload(x, a); err != nil {
			t.Fatal(err)
		}
		// y must see a, and z must see b, though both Adds are recorded
		// before anything is submitted.
		if err := acc.Add(x, x, y); err != nil {
			t.Fatal(err)
		}
		if err := acc.Upload(x, b); err != nil {
			t.Fatal(err)
		}
		if err := acc.Add(x, x, z); err != nil {
			t.Fatal(err)
		}
		for _, c := range []struct {
			name string
			t    tensor.Tensor
			src  *array.AF32
		}{{"y", y, a}, {"z", z, b}} {
			got := array.MakeAF32(n)
			if err := acc.Download(got, c.t); err != nil {
				t.Fatal(err)
			}
			want := slices.Clone(c.src.V)
			for i := range want {
				want[i] *= 2
			}
			if i := firstDiff(got.V, want); i >= 0 {
				t.Fatalf("%s[%d] = %v, want %v", c.name, i, got.V[i], want[i])
			}
		}
	})
}

func firstDiff(got, want []float32) int {
	for i := range want {
		if got[i] != want[i] {
			return i
		}
	}
	return -1
}
