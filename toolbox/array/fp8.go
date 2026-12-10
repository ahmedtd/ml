package array

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// F8E4M3Max is the largest finite F8_E4M3 value.
const F8E4M3Max = 448

// F32ToF8E4M3 rounds f to the nearest F8_E4M3 value, ties to even, as
// PyTorch's cast to float8_e4m3fn does.  Values beyond ±F8E4M3Max saturate
// to it (PyTorch gives NaN), and NaN stays NaN.
func F32ToF8E4M3(f float32) uint8 {
	var sign uint8
	if math.Signbit(float64(f)) {
		sign = 0x80
	}
	a := math.Abs(float64(f))
	switch {
	case math.IsNaN(a):
		return sign | 0x7f
	case a >= F8E4M3Max:
		return sign | 0x7e
	case a < 0x1p-6:
		// Subnormal: a multiple of 2^-9.  Rounding up to 8 gives 0x08, the
		// smallest normal, so no special case is needed.
		return sign | uint8(math.RoundToEven(a*0x1p9))
	}
	// a = q × 2^(e-3) with 8 ≤ q ≤ 16 after rounding.  q = 16 carries into
	// the exponent, which the sum below does by itself.
	_, exp := math.Frexp(a) // a = frac × 2^exp, 0.5 ≤ frac < 1
	e := exp - 1
	q := int(math.RoundToEven(math.Ldexp(a, 3-e)))
	b := (e+7)<<3 + q - 8
	if b > 0x7e {
		b = 0x7e // 464 ≤ a < 480 rounds to 480, which isn't finite.
	}
	return sign | uint8(b)
}

// QuantizeF8E4M3Rows converts a (rows, cols) BF16 matrix to F8_E4M3 with a
// scale per row: row r is stored as w[r, :] / scale[r], rounded, where
// scale[r] is the row's largest magnitude over F8E4M3Max, so that each row
// uses the whole F8_E4M3 range.  w[r, :] ≈ q[r, :] × scale[r].  An all-zero
// row gets scale 1.
func QuantizeF8E4M3Rows(src []uint16, rows, cols int) (q []uint8, scale []float32) {
	if len(src) != rows*cols {
		panic(fmt.Sprintf("QuantizeF8E4M3Rows: %d values for %d×%d", len(src), rows, cols))
	}
	q = make([]uint8, len(src))
	scale = make([]float32, rows)
	var wg sync.WaitGroup
	workers := runtime.GOMAXPROCS(0)
	per := (rows + workers - 1) / workers
	for start := 0; start < rows; start += per {
		end := min(start+per, rows)
		wg.Go(func() {
			for r := start; r < end; r++ {
				row := src[r*cols : (r+1)*cols]
				var m float32
				for _, h := range row {
					m = max(m, math.Float32frombits(uint32(h&0x7fff)<<16))
				}
				s := m / F8E4M3Max
				if s == 0 {
					s = 1
				}
				scale[r] = s
				out := q[r*cols : (r+1)*cols]
				for i, h := range row {
					out[i] = F32ToF8E4M3(math.Float32frombits(uint32(h)<<16) / s)
				}
			}
		})
	}
	wg.Wait()
	return q, scale
}
