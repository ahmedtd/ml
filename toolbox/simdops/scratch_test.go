package simdops

import (
	"fmt"
	"testing"
)

func TestTransposeMul(t *testing.T) {
	// Include shapes that aren't multiples of transposeBlock.
	for _, shape := range [][2]int{{0, 0}, {1, 1}, {1, 70}, {70, 1}, {31, 33}, {64, 32}, {100, 37}} {
		rows, cols := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", rows, cols), func(t *testing.T) {
			a := make([]float32, rows*cols)
			g := make([]float32, rows*cols)
			for i := range a {
				a[i] = float32(i)
				g[i] = float32(i%7) - 3
			}
			for _, gate := range [][]float32{nil, g} {
				dst := make([]float32, rows*cols)
				transposeMul(dst, a, gate, rows, cols)
				for r := range rows {
					for c := range cols {
						want := a[r*cols+c]
						if gate != nil {
							want *= gate[r*cols+c]
						}
						if got := dst[c*rows+r]; got != want {
							t.Fatalf("gate=%v: dst[%d, %d] = %v, want %v", gate != nil, c, r, got, want)
						}
					}
				}
			}
		})
	}
}
