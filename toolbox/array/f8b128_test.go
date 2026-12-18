package array

import (
	"math/rand"
	"testing"
)

// TestPackF8B128 checks that packing a matrix with 2-D block scales, as an
// fp8 checkpoint stores it, and decoding it gives each value times its
// block's scale, for a row count that isn't a whole number of blocks.
func TestPackF8B128(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	const rows, cols, blockRows = 5, 256, 2
	w := make([]uint8, rows*cols)
	for i := range w {
		w[i] = uint8(r.Intn(256))
		if w[i]&0x7f == 0x7f {
			w[i] = 0 // not NaN
		}
	}
	scales := make([]float32, 3*2)
	for i := range scales {
		scales[i] = r.Float32() + 0.5
	}
	packed := make([]byte, rows*cols/128*132)
	PackF8B128(packed, w, scales, rows, cols, blockRows)
	got := make([]float32, rows*cols)
	DecodeF8B128(got, packed)
	plain := make([]float32, rows*cols)
	F8E4M3ToF32(plain, w)
	for i := range rows {
		for j := range cols {
			want := plain[i*cols+j] * scales[i/blockRows*2+j/128]
			if g := got[i*cols+j]; g != want {
				t.Fatalf("value (%d, %d) = %v, want %v", i, j, g, want)
			}
		}
	}
}
