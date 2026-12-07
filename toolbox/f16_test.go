package toolbox

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Conformance tests for F16 tensors: storage round trips, the operations that
// accept F16 weights (which must give the same results as with the widened
// F32 weights), and rejection everywhere else.

// randF16 returns n random finite half-precision values of magnitude about
// 2^-5 to 2^3, as raw bits.
func randF16(r *rand.Rand, n int) []uint16 {
	bits := make([]uint16, n)
	for i := range bits {
		sign := uint16(r.Intn(2)) << 15
		exp := uint16(10+r.Intn(8)) << 10
		bits[i] = sign | exp | uint16(r.Intn(1<<10))
	}
	return bits
}

// upF16 allocates an F16 tensor holding bits, and returns it with the F32
// tensor holding the same (widened) values.
func upF16(t *testing.T, acc Accelerator, bits []uint16, shape ...int) (f16, f32 Tensor) {
	t.Helper()
	h, err := acc.AllocF16(shape...)
	if err != nil {
		t.Fatalf("AllocF16(%v): %v", shape, err)
	}
	if h.DType() != tensor.F16 {
		t.Fatalf("AllocF16 tensor has DType %v", h.DType())
	}
	if err := acc.UploadF16(h, bits); err != nil {
		t.Fatalf("UploadF16: %v", err)
	}
	wide := array.MakeAF32(shape...)
	array.F16ToF32(wide.V, bits)
	return h, up(t, acc, wide)
}

func checkEqual(t *testing.T, name string, got, want *array.AF32) {
	t.Helper()
	if !slices.Equal(got.Shape, want.Shape) {
		t.Fatalf("%s has shape %v, want %v", name, got.Shape, want.Shape)
	}
	for i := range want.V {
		if got.V[i] != want.V[i] {
			t.Fatalf("%s.V[%d] = %v, want %v (with F32 weights)", name, i, got.V[i], want.V[i])
		}
	}
}

func TestF16(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))

			// Odd sizes, so that rows start in the high half of a packed word.
			t.Run("round trip", func(t *testing.T) {
				for _, shape := range [][]int{{1}, {3, 5}, {2, 3, 7}} {
					bits := randF16(r, tensor.Size(shape))
					h, f := upF16(t, acc, bits, shape...)
					checkEqual(t, "Download(F16)", down(t, acc, h), down(t, acc, f))
				}
			})

			// The F16 kernels must compute exactly what the F32 kernels do
			// on the widened values.
			t.Run("Dense", func(t *testing.T) {
				const in, out = 37, 19
				wh, wf := upF16(t, acc, randF16(r, out*in), out, in)
				x, b := up(t, acc, randAF32(r, 2, 5, in)), up(t, acc, randAF32(r, out))
				yh, yf := alloc(t, acc, 2, 5, out), alloc(t, acc, 2, 5, out)
				if err := acc.Dense(wh, x, b, yh); err != nil {
					t.Fatalf("Dense(F16 w): %v", err)
				}
				if err := acc.Dense(wf, x, b, yf); err != nil {
					t.Fatal(err)
				}
				checkEqual(t, "Dense(F16 w)", down(t, acc, yh), down(t, acc, yf))
			})

			t.Run("BackpropDjdx", func(t *testing.T) {
				const in, out = 37, 19
				wh, wf := upF16(t, acc, randF16(r, out*in), out, in)
				djdy := up(t, acc, randAF32(r, 7, out))
				prior := randAF32(r, 7, in)
				dh, df := up(t, acc, prior), up(t, acc, prior)
				if err := acc.BackpropDjdx(djdy, wh, dh); err != nil {
					t.Fatalf("BackpropDjdx(F16 w): %v", err)
				}
				if err := acc.BackpropDjdx(djdy, wf, df); err != nil {
					t.Fatal(err)
				}
				checkEqual(t, "BackpropDjdx(F16 w)", down(t, acc, dh), down(t, acc, df))
			})

			t.Run("Embedding", func(t *testing.T) {
				const vocab, dim = 11, 7
				wh, wf := upF16(t, acc, randF16(r, vocab*dim), vocab, dim)
				ids := up(t, acc, &array.AF32{V: []float32{0, 3, 10, 5, 3, -1, 11, 2.5}, Shape: []int{2, 4}})
				yh, yf := alloc(t, acc, 2, 4, dim), alloc(t, acc, 2, 4, dim)
				if err := acc.Embedding(wh, ids, yh); err != nil {
					t.Fatalf("Embedding(F16 w): %v", err)
				}
				if err := acc.Embedding(wf, ids, yf); err != nil {
					t.Fatal(err)
				}
				checkEqual(t, "Embedding(F16 w)", down(t, acc, yh), down(t, acc, yf))
			})

			t.Run("rejected", func(t *testing.T) {
				h, _ := upF16(t, acc, randF16(r, 6), 2, 3)
				f := up(t, acc, randAF32(r, 2, 3))
				y := alloc(t, acc, 2, 3)
				wantErr(t, "Add(F16, F32)", acc.Add(h, f, y), "must be F32")
				wantErr(t, "Add(F32, F16)", acc.Add(f, h, y), "must be F32")
				wantErr(t, "Add into F16", acc.Add(f, f, h), "must be F32")
				wantErr(t, "Upload into F16", acc.Upload(h, randAF32(r, 2, 3)), "must be F32")
				wantErr(t, "UploadF16 into F32", acc.UploadF16(f, randF16(r, 6)), "want F16")
				wantErr(t, "UploadF16 wrong size", acc.UploadF16(h, randF16(r, 5)), "elements")
				// Only w may be F16.
				b := up(t, acc, randAF32(r, 2))
				w := up(t, acc, randAF32(r, 2, 3))
				wantErr(t, "Dense(F16 x)", acc.Dense(w, h, b, alloc(t, acc, 2, 2)), "must be F32")
				wantErr(t, "BackpropDjdw into F16", acc.BackpropDjdw(f, alloc(t, acc, 2, 2), h), "must be F32")
				ids := up(t, acc, &array.AF32{V: []float32{0}, Shape: []int{1}})
				wantErr(t, "EmbeddingBackpropDjdw into F16", acc.EmbeddingBackpropDjdw(ids, alloc(t, acc, 1, 3), h), "must be F32")
				acc.Free(h)
			})
		})
	}
}
