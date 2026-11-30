package simdops

import "sync"

// scratchPool holds float32 buffers for the transposed copies the backprop
// methods make internally.  Pooling them keeps Accelerator stateless without
// allocating megabytes per call.
var scratchPool = sync.Pool{
	New: func() any { return new([]float32) },
}

// getScratch returns a buffer of length n from the pool.  Its contents are
// unspecified.  Return it with putScratch.
func getScratch(n int) *[]float32 {
	p := scratchPool.Get().(*[]float32)
	if cap(*p) < n {
		*p = make([]float32, n)
	}
	*p = (*p)[:n]
	return p
}

func putScratch(p *[]float32) {
	scratchPool.Put(p)
}

// transposeBlock is the edge length of the square blocks transposeMul works
// through.  32x32 float32 blocks of source and destination fit comfortably in
// L1 cache.
const transposeBlock = 32

// transposeMul writes the transpose of the (rows, cols) row-major matrix a ⊙ g
// into dst, which is (cols, rows) row-major:
//
//	dst[c*rows + r] = a[r*cols + c] * g[r*cols + c]
//
// g may be nil, in which case it is treated as all ones.  It works in square
// blocks so that both the reads and the writes stay within a few cache lines.
func transposeMul(dst, a, g []float32, rows, cols int) {
	if len(a) != rows*cols || len(dst) != rows*cols || (g != nil && len(g) != rows*cols) {
		panic("transposeMul: slice lengths don't match shape")
	}
	for r0 := 0; r0 < rows; r0 += transposeBlock {
		r1 := min(r0+transposeBlock, rows)
		for c0 := 0; c0 < cols; c0 += transposeBlock {
			c1 := min(c0+transposeBlock, cols)
			for r := r0; r < r1; r++ {
				aRow := a[r*cols : r*cols+cols]
				if g == nil {
					for c := c0; c < c1; c++ {
						dst[c*rows+r] = aRow[c]
					}
				} else {
					gRow := g[r*cols : r*cols+cols]
					for c := c0; c < c1; c++ {
						dst[c*rows+r] = aRow[c] * gRow[c]
					}
				}
			}
		}
	}
}
