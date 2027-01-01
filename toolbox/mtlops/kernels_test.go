//go:build darwin && arm64

package mtlops

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestMatMulRows checks products with few rows of a, which use the
// matmul_rows and matmul_blocks kernels, or just miss, against SIMD's.
func TestMatMulRows(t *testing.T) {
	acc := newTestAccelerator(t)
	var simd simdops.Accelerator
	r := rand.New(rand.NewSource(1))
	for _, c := range []struct{ batch, m, k, n int }{
		{1, 1, 1, 1}, {8, 2, 256, 1281}, {8, 2, 1281, 256}, {3, 1, 7, 35}, {3, 3, 35, 7},
		{2, 4, 65, 66}, {2, 4, 31, 129}, {2, 5, 33, 130}, {1, 16, 512, 1024}, {1, 16, 1024, 512}, {3, 8, 40, 296}, {3, 8, 296, 40}, {2, 16, 8, 8}, {1, 16, 512, 1025}, {1, 16, 1025, 512}, {2, 17, 33, 130},
	} {
		for _, transB := range []bool{false, true} {
			t.Run(fmt.Sprintf("%+v transB=%v", c, transB), func(t *testing.T) {
				a := randAF32(r, c.batch, c.m, c.k)
				b := randAF32(r, c.batch, c.k, c.n)
				if transB {
					b = randAF32(r, c.batch, c.n, c.k)
				}
				p := matmul.Params{TransB: transB, Scale: 0.7}
				want := upload(t, simd, array.MakeAF32(c.batch, c.m, c.n))
				if err := simd.MatMul(upload(t, simd, a), upload(t, simd, b), want, p); err != nil {
					t.Fatal(err)
				}
				got := upload(t, acc, array.MakeAF32(c.batch, c.m, c.n))
				if err := acc.MatMul(upload(t, acc, a), upload(t, acc, b), got, p); err != nil {
					t.Fatal(err)
				}
				if d := maxDiff(download(t, acc, got).V, download(t, simd, want).V); d > 1e-4 {
					t.Errorf("max difference %g", d)
				}
			})
		}
	}
}

// TestMatMulKernels checks each of the tiled matmul kernels, for every
// combination of flags, against SIMD's.
func TestMatMulKernels(t *testing.T) {
	acc := newTestAccelerator(t)
	var simd simdops.Accelerator
	r := rand.New(rand.NewSource(2))
	for _, c := range []struct {
		batch, m, k, n int
		want           *kernel
	}{
		{3, 21, 37, 50, acc.matmulSmall},
		{8, 200, 35, 300, acc.matmul},
		{32, 128, 16, 128, acc.matmul},
	} {
		if k, _ := acc.matmulKernel(c.m, c.n, c.batch); k != c.want {
			t.Errorf("%dx%dx%dx%d uses %s", c.batch, c.m, c.k, c.n, k.label)
		}
		for flags := range 8 {
			p := matmul.Params{TransA: flags&1 != 0, TransB: flags&2 != 0, Accumulate: flags&4 != 0, Scale: 0.7}
			t.Run(fmt.Sprintf("%s %+v", c.want.label, p), func(t *testing.T) {
				a, b := randAF32(r, c.batch, c.m, c.k), randAF32(r, c.batch, c.k, c.n)
				if p.TransA {
					a = randAF32(r, c.batch, c.k, c.m)
				}
				if p.TransB {
					b = randAF32(r, c.batch, c.n, c.k)
				}
				y := randAF32(r, c.batch, c.m, c.n)
				want, got := upload(t, simd, y), upload(t, acc, y)
				if err := simd.MatMul(upload(t, simd, a), upload(t, simd, b), want, p); err != nil {
					t.Fatal(err)
				}
				if err := acc.MatMul(upload(t, acc, a), upload(t, acc, b), got, p); err != nil {
					t.Fatal(err)
				}
				if d := maxDiff(download(t, acc, got).V, download(t, simd, want).V); d > 1e-4 {
					t.Errorf("max difference %g", d)
				}
			})
		}
	}
}

// TestDenseKernels checks Dense with w in every format, for numbers of rows
// that use each of its kernels, against SIMD's product with the same w
// decoded to float32.
func TestDenseKernels(t *testing.T) {
	acc := newTestAccelerator(t)
	var simd simdops.Accelerator
	r := rand.New(rand.NewSource(3))
	for _, dtype := range []tensor.DType{tensor.F32, tensor.F16, tensor.BF16, tensor.F8E4M3, tensor.Q8_0, tensor.Q4_K, tensor.Q6_K, tensor.F8B128} {
		for _, size := range [][2]int{{35, 77}, {256, 1}, {768, 131}} {
			I, O := size[0], size[1]
			if dtype.IsQuant() && I%256 != 0 {
				continue
			}
			var w tensor.Tensor
			var err error
			// Small random weights, whatever their bits.
			switch {
			case dtype == tensor.F32:
				w = upload(t, acc, randAF32(r, O, I))
			case dtype.Is16():
				bits := make([]uint16, O*I)
				for i := range bits {
					top := 0x3c00
					if dtype == tensor.BF16 {
						top = 0x3f80
					}
					bits[i] = uint16(r.Intn(2)<<15 | r.Intn(top))
				}
				if w, err = acc.Alloc16(dtype, O, I); err == nil {
					err = acc.Upload16(w, bits)
				}
			case dtype == tensor.F8E4M3:
				bits := make([]uint8, O*I)
				for i := range bits {
					bits[i] = uint8(r.Intn(2)<<7 | r.Intn(0x38))
				}
				if w, err = acc.Alloc8(O, I); err == nil {
					err = acc.Upload8(w, bits)
				}
			default:
				if w, err = acc.AllocQuant(dtype, O, I); err == nil {
					err = acc.UploadQuant(w, randBlocks(t, r, dtype, O, I))
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			// Decoded by the host.
			wa := download(t, acc, w)
			for _, rows := range []int{1, 2, 4, 5, 16, 17, 130} {
				t.Run(fmt.Sprintf("%v %dx%d rows=%d", dtype, O, I, rows), func(t *testing.T) {
					x, b := randAF32(r, rows, I), randAF32(r, O)
					want := upload(t, simd, array.MakeAF32(rows, O))
					if err := simd.Dense(upload(t, simd, wa), upload(t, simd, x), upload(t, simd, b), want); err != nil {
						t.Fatal(err)
					}
					got := upload(t, acc, array.MakeAF32(rows, O))
					if err := acc.Dense(w, upload(t, acc, x), upload(t, acc, b), got); err != nil {
						t.Fatal(err)
					}
					// K-quants with many rows are rounded to bfloat16 first.
					wantV := download(t, simd, want).V
					tol := 1e-5
					if dtype.IsQuant() && rows > tileSize {
						tol = 0x1p-8
					}
					scale := 1 + maxDiff(wantV, make([]float32, len(wantV)))
					if d := maxDiff(download(t, acc, got).V, wantV); d > tol*scale {
						t.Errorf("max difference %g, with values up to %g", d, scale)
					}
				})
			}
		}
	}
}

// randBlocks returns random blocks for an (O, I) tensor, with scales that are
// small and finite.
func randBlocks(t *testing.T, r *rand.Rand, dtype tensor.DType, O, I int) []byte {
	t.Helper()
	n, err := dtype.QuantBytes([]int{O, I})
	if err != nil {
		t.Fatal(err)
	}
	b := make([]byte, n)
	r.Read(b)
	// Each block's size, and the offsets of its float16 scales.
	half := func(at int) { b[at], b[at+1] = byte(r.Intn(256)), 0x10|byte(r.Intn(8)) }
	switch dtype {
	case tensor.Q8_0:
		for i := 0; i < n; i += 34 {
			half(i)
		}
	case tensor.Q4_K:
		for i := 0; i < n; i += 144 {
			half(i)
			half(i + 2)
		}
	case tensor.Q6_K:
		for i := 0; i < n; i += 210 {
			half(i + 208)
		}
	case tensor.F8B128:
		for i := 0; i < n; i += 132 {
			b[i+2], b[i+3] = byte(r.Intn(128)), 0x3e // about 1/8 to 1/4
			for j := 4; j < 132; j++ {
				b[i+j] = byte(r.Intn(2)<<7 | r.Intn(0x38))
			}
		}
	}
	return b
}

// TestNormalizeMul checks NormalizeMul against SIMD's Normalize and Mul.
func TestNormalizeMul(t *testing.T) {
	acc := newTestAccelerator(t)
	var simd simdops.Accelerator
	r := rand.New(rand.NewSource(4))
	for _, shape := range [][]int{{1, 3840}, {5, 7}, {3, 2, 300}} {
		for _, center := range []bool{false, true} {
			x, w := randAF32(r, shape...), randAF32(r, shape[len(shape)-1])
			norm, want := upload(t, simd, array.MakeAF32(shape...)), upload(t, simd, array.MakeAF32(shape...))
			if err := simd.Normalize(upload(t, simd, x), norm, 1e-6, center); err != nil {
				t.Fatal(err)
			}
			if err := simd.Mul(norm, upload(t, simd, w), want); err != nil {
				t.Fatal(err)
			}
			got := upload(t, acc, array.MakeAF32(shape...))
			if err := acc.NormalizeMul(upload(t, acc, x), upload(t, acc, w), got, 1e-6, center); err != nil {
				t.Fatal(err)
			}
			if d := maxDiff(download(t, acc, got).V, download(t, simd, want).V); d > 1e-5 {
				t.Errorf("%v center=%v: max difference %g", shape, center, d)
			}
		}
	}
}

// BenchmarkGlobalAttention times the products of one token's attention in a
// global layer of Gemma 4 12B, with 4096 keys.
func BenchmarkGlobalAttention(b *testing.B) {
	const G, T, D = 16, 4096, 512
	acc := newTestAccelerator(b)
	q, kv := upload(b, acc, array.MakeAF32(1, G, D)), upload(b, acc, array.MakeAF32(1, T, D))
	s, y := upload(b, acc, array.MakeAF32(1, G, T)), upload(b, acc, array.MakeAF32(1, G, D))
	b.Run("qk", func(b *testing.B) {
		benchmarkProduct(b, acc, 2*G*T*D, func() error { return acc.MatMul(q, kv, s, matmul.Params{TransB: true}) })
	})
	b.Run("sv", func(b *testing.B) {
		benchmarkProduct(b, acc, 2*G*T*D, func() error { return acc.MatMul(s, kv, y, matmul.Params{}) })
	})
}
