package array

import (
	"math"
	"math/rand/v2"
	"testing"
)

// nearestF8E4M3 finds F32ToF8E4M3(f) by searching every finite F8_E4M3
// value for the nearest, preferring an even bit pattern on a tie.
func nearestF8E4M3(f float32) uint8 {
	best, bestDist := uint8(0), math.Inf(1)
	for b := range 256 {
		v := f8e4m3Table[b]
		if math.IsNaN(float64(v)) || math.Signbit(float64(v)) != math.Signbit(float64(f)) {
			continue
		}
		d := math.Abs(float64(v) - float64(f))
		if d < bestDist || d == bestDist && b%2 == 0 {
			best, bestDist = uint8(b), d
		}
	}
	return best
}

func TestF32ToF8E4M3(t *testing.T) {
	var cases []float32
	// Every finite value, every midpoint between neighbors (ties), and
	// points just either side of each midpoint.
	for b := range 0x7f {
		v := f8e4m3Table[b]
		cases = append(cases, v)
		if b < 0x7e {
			mid := (v + f8e4m3Table[b+1]) / 2
			cases = append(cases, mid, math.Nextafter32(mid, 0), math.Nextafter32(mid, 1000))
		}
	}
	r := rand.New(rand.NewPCG(1, 2))
	for range 100000 {
		cases = append(cases, float32(math.Ldexp(r.Float64(), r.IntN(20)-12)))
	}
	for _, c := range cases {
		for _, f := range []float32{c, -c} {
			if got, want := F32ToF8E4M3(f), nearestF8E4M3(f); got != want {
				t.Fatalf("F32ToF8E4M3(%g) = %#x (%g), want %#x (%g)", f, got, f8e4m3Table[got], want, f8e4m3Table[want])
			}
		}
	}
	for _, tc := range []struct {
		f    float32
		want uint8
	}{
		{448, 0x7e}, {470, 0x7e}, {1e9, 0x7e}, {-1e9, 0xfe},
		{float32(math.NaN()), 0x7f}, {0x1p-10, 0}, {0x1p-10 + 0x1p-20, 1},
	} {
		if got := F32ToF8E4M3(tc.f); got != tc.want {
			t.Errorf("F32ToF8E4M3(%g) = %#x, want %#x", tc.f, got, tc.want)
		}
	}
}

func TestQuantizeF8E4M3Rows(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	rows, cols := 37, 300
	src := make([]uint16, rows*cols)
	f := make([]float32, len(src))
	for i := range src {
		src[i] = uint16(math.Float32bits(float32(r.NormFloat64()*0.02)) >> 16)
		if i/cols == 5 {
			src[i] = 0 // an all-zero row
		}
	}
	BF16ToF32(f, src)
	q, scale := QuantizeF8E4M3Rows(src, rows, cols)
	if scale[5] != 1 {
		t.Errorf("zero row has scale %g, want 1", scale[5])
	}
	var errSq, sumSq float64
	for row := range rows {
		var m float32
		for _, v := range f[row*cols : (row+1)*cols] {
			m = max(m, float32(math.Abs(float64(v))))
		}
		if row != 5 && scale[row] != m/F8E4M3Max {
			t.Errorf("row %d: scale %g, want %g", row, scale[row], m/F8E4M3Max)
		}
		for i := row * cols; i < (row+1)*cols; i++ {
			if want := F32ToF8E4M3(f[i] / scale[row]); q[i] != want {
				t.Fatalf("q[%d] = %#x, want %#x", i, q[i], want)
			}
			d := float64(f8e4m3Table[q[i]]*scale[row] - f[i])
			errSq += d * d
			sumSq += float64(f[i]) * float64(f[i])
		}
	}
	// e4m3's 3 mantissa bits give about 2.6% relative error on Gaussian
	// rows, as measured on Gemma 4's weights.
	if rel := math.Sqrt(errSq / sumSq); rel > 0.03 {
		t.Errorf("relative error %.4f, want under 0.03", rel)
	}
}
