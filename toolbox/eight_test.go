package toolbox

import (
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Conformance tests for 8-bit (F8E4M3) tensors, as Test16BitWeights.

// rand8 returns n random finite F8E4M3 values, as raw bits: uniform over the
// bit patterns, so that subnormals are included.
func rand8(r *rand.Rand, n int) []uint8 {
	bits := make([]uint8, n)
	for i := range bits {
		bits[i] = uint8(r.Intn(2))<<7 | uint8(r.Intn(0x7f))
	}
	return bits
}

// up8 allocates an 8-bit tensor holding bits, and returns it with the F32
// tensor holding the same (widened) values.
func up8(t *testing.T, acc Accelerator, bits []uint8, shape ...int) (q, wide Tensor) {
	t.Helper()
	q, err := acc.Alloc8(shape...)
	if err != nil {
		t.Fatalf("Alloc8(%v): %v", shape, err)
	}
	if q.DType() != tensor.F8E4M3 {
		t.Fatalf("Alloc8 tensor has DType %v", q.DType())
	}
	if err := acc.Upload8(q, bits); err != nil {
		t.Fatalf("Upload8: %v", err)
	}
	w := array.MakeAF32(shape...)
	array.F8E4M3ToF32(w.V, bits)
	return q, up(t, acc, w)
}

func Test8BitWeights(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))

			t.Run("round trip", func(t *testing.T) {
				// Every length modulo 4, and one that's uploaded through
				// wgpuops's staging buffers.
				for _, shape := range [][]int{{1}, {2}, {3, 5}, {2, 2, 7}, {1<<20 + 3}} {
					q, wide := up8(t, acc, rand8(r, tensor.Size(shape)), shape...)
					checkEqual(t, "Download(8-bit)", down(t, acc, q), down(t, acc, wide))
					acc.Free(q)
					acc.Free(wide)
				}
			})

			// Every bit pattern, as the kernels decode it.
			t.Run("all values", func(t *testing.T) {
				bits := make([]uint8, 256)
				for i := range bits {
					bits[i] = uint8(i)
				}
				q, _ := up8(t, acc, bits, 1, 256)
				ids := up(t, acc, array.MakeAF32(1))
				y := alloc(t, acc, 1, 256)
				if err := acc.Embedding(q, ids, y); err != nil {
					t.Fatal(err)
				}
				want := make([]float32, 256)
				array.F8E4M3ToF32(want, bits)
				for i, got := range down(t, acc, y).V {
					nan := want[i] != want[i]
					if nan != (got != got) || !nan && math.Float32bits(got) != math.Float32bits(want[i]) {
						t.Errorf("%#02x decoded as %v, want %v", i, got, want[i])
					}
				}
			})

			t.Run("Dense", func(t *testing.T) {
				const in, out = 37, 19
				wq, wf := up8(t, acc, rand8(r, out*in), out, in)
				b := up(t, acc, randAF32(r, out))
				// Batches of 10, 1 (the GPU's matrix-vector kernel), and 90.
				for _, batch := range [][]int{{2, 5}, {1}, {3, 30}} {
					x := up(t, acc, randAF32(r, append(batch, in)...))
					yq, yf := alloc(t, acc, append(batch, out)...), alloc(t, acc, append(batch, out)...)
					if err := acc.Dense(wq, x, b, yq); err != nil {
						t.Fatalf("Dense(8-bit w): %v", err)
					}
					if err := acc.Dense(wf, x, b, yf); err != nil {
						t.Fatal(err)
					}
					checkEqual(t, "Dense(8-bit w)", down(t, acc, yq), down(t, acc, yf))
				}
			})

			t.Run("BackpropDjdx", func(t *testing.T) {
				const in, out = 37, 19
				wq, wf := up8(t, acc, rand8(r, out*in), out, in)
				djdy, prior := up(t, acc, randAF32(r, 7, out)), randAF32(r, 7, in)
				dq, df := up(t, acc, prior), up(t, acc, prior)
				if err := acc.BackpropDjdx(djdy, wq, dq); err != nil {
					t.Fatalf("BackpropDjdx(8-bit w): %v", err)
				}
				if err := acc.BackpropDjdx(djdy, wf, df); err != nil {
					t.Fatal(err)
				}
				checkEqual(t, "BackpropDjdx(8-bit w)", down(t, acc, dq), down(t, acc, df))
			})

			t.Run("Embedding", func(t *testing.T) {
				const vocab, dim = 11, 7
				wq, wf := up8(t, acc, rand8(r, vocab*dim), vocab, dim)
				ids := up(t, acc, &array.AF32{V: []float32{0, 3, 10, 5, -1, 11}, Shape: []int{2, 3}})
				yq, yf := alloc(t, acc, 2, 3, dim), alloc(t, acc, 2, 3, dim)
				if err := acc.Embedding(wq, ids, yq); err != nil {
					t.Fatalf("Embedding(8-bit w): %v", err)
				}
				if err := acc.Embedding(wf, ids, yf); err != nil {
					t.Fatal(err)
				}
				checkEqual(t, "Embedding(8-bit w)", down(t, acc, yq), down(t, acc, yf))
			})

			t.Run("rejected", func(t *testing.T) {
				q, f32 := up8(t, acc, rand8(r, 6), 2, 3)
				h, err := acc.Alloc16(tensor.BF16, 2, 3)
				if err != nil {
					t.Fatal(err)
				}
				wantErr(t, "Add(8-bit, F32)", acc.Add(q, f32, alloc(t, acc, 2, 3)), "must be F32")
				wantErr(t, "Upload into 8-bit", acc.Upload(q, randAF32(r, 2, 3)), "must be F32")
				wantErr(t, "Upload16 into 8-bit", acc.Upload16(q, make([]uint16, 6)), "16-bit")
				wantErr(t, "Upload8 into F32", acc.Upload8(f32, rand8(r, 6)), "8-bit")
				wantErr(t, "Upload8 into BF16", acc.Upload8(h, rand8(r, 6)), "8-bit")
				wantErr(t, "Upload8 wrong size", acc.Upload8(q, rand8(r, 5)), "elements")
			})

			t.Run("Reshape", func(t *testing.T) {
				q, wide := up8(t, acc, rand8(r, 6), 2, 3)
				q, err := acc.Reshape(q, 3, 2)
				if err != nil {
					t.Fatal(err)
				}
				want := down(t, acc, wide)
				want.Shape = []int{3, 2}
				checkEqual(t, "reshaped", down(t, acc, q), want)
			})
		})
	}
}
