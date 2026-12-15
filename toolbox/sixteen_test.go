package toolbox

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Conformance tests for 16-bit tensors (F16 and BF16): storage round trips,
// the operations that accept 16-bit weights (which must give the same
// results as with the widened F32 weights), and rejection everywhere else.

// format16 is a 16-bit storage format, with a generator of test values.
type format16 struct {
	dtype tensor.DType
	// rand returns n random finite values of magnitude about 2^-5 to 2^3, as
	// raw bits.
	rand  func(r *rand.Rand, n int) []uint16
	widen func(dst []float32, src []uint16)
}

var formats16 = []format16{
	{tensor.F16, func(r *rand.Rand, n int) []uint16 {
		bits := make([]uint16, n)
		for i := range bits {
			sign := uint16(r.Intn(2)) << 15
			exp := uint16(10+r.Intn(8)) << 10
			bits[i] = sign | exp | uint16(r.Intn(1<<10))
		}
		return bits
	}, array.F16ToF32},
	{tensor.BF16, func(r *rand.Rand, n int) []uint16 {
		bits := make([]uint16, n)
		for i := range bits {
			sign := uint16(r.Intn(2)) << 15
			exp := uint16(122+r.Intn(8)) << 7
			bits[i] = sign | exp | uint16(r.Intn(1<<7))
		}
		return bits
	}, array.BF16ToF32},
}

// up16 allocates a 16-bit tensor holding bits, and returns it with the F32
// tensor holding the same (widened) values.
func up16(t *testing.T, acc Accelerator, f format16, bits []uint16, shape ...int) (h, wide Tensor) {
	t.Helper()
	h, err := acc.Alloc16(f.dtype, shape...)
	if err != nil {
		t.Fatalf("Alloc16(%v, %v): %v", f.dtype, shape, err)
	}
	if h.DType() != f.dtype {
		t.Fatalf("Alloc16(%v) tensor has DType %v", f.dtype, h.DType())
	}
	if err := acc.Upload16(h, bits); err != nil {
		t.Fatalf("Upload16: %v", err)
	}
	w := array.MakeAF32(shape...)
	f.widen(w.V, bits)
	return h, up(t, acc, w)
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

func Test16BitWeights(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		for _, f := range formats16 {
			t.Run(accName+"/"+f.dtype.String(), func(t *testing.T) {
				r := rand.New(rand.NewSource(1))

				// Odd sizes, so that rows start in the high half of a packed word.
				t.Run("round trip", func(t *testing.T) {
					for _, shape := range [][]int{{1}, {3, 5}, {2, 3, 7}} {
						bits := f.rand(r, tensor.Size(shape))
						h, wide := up16(t, acc, f, bits, shape...)
						checkEqual(t, "Download(16-bit)", down(t, acc, h), down(t, acc, wide))
					}
				})

				// The 16-bit kernels must compute exactly what the F32 kernels do
				// on the widened values.
				t.Run("Dense", func(t *testing.T) {
					const in, out = 37, 19
					wh, wf := up16(t, acc, f, f.rand(r, out*in), out, in)
					b := up(t, acc, randAF32(r, out))
					// Batches of 10, 1 (the GPU's matrix-vector kernel), and 90.
					for _, batch := range [][]int{{2, 5}, {1}, {3, 30}} {
						x := up(t, acc, randAF32(r, append(batch, in)...))
						yh, yf := alloc(t, acc, append(batch, out)...), alloc(t, acc, append(batch, out)...)
						if err := acc.Dense(wh, x, b, yh); err != nil {
							t.Fatalf("Dense(16-bit w): %v", err)
						}
						if err := acc.Dense(wf, x, b, yf); err != nil {
							t.Fatal(err)
						}
						checkEqual(t, "Dense(16-bit w)", down(t, acc, yh), down(t, acc, yf))
					}
				})

				t.Run("BackpropDjdx", func(t *testing.T) {
					const in, out = 37, 19
					wh, wf := up16(t, acc, f, f.rand(r, out*in), out, in)
					djdy := up(t, acc, randAF32(r, 7, out))
					prior := randAF32(r, 7, in)
					dh, df := up(t, acc, prior), up(t, acc, prior)
					if err := acc.BackpropDjdx(djdy, wh, dh); err != nil {
						t.Fatalf("BackpropDjdx(16-bit w): %v", err)
					}
					if err := acc.BackpropDjdx(djdy, wf, df); err != nil {
						t.Fatal(err)
					}
					checkEqual(t, "BackpropDjdx(16-bit w)", down(t, acc, dh), down(t, acc, df))
				})

				t.Run("Embedding", func(t *testing.T) {
					const vocab, dim = 11, 7
					wh, wf := up16(t, acc, f, f.rand(r, vocab*dim), vocab, dim)
					ids := up(t, acc, &array.AF32{V: []float32{0, 3, 10, 5, 3, -1, 11, 2.5}, Shape: []int{2, 4}})
					yh, yf := alloc(t, acc, 2, 4, dim), alloc(t, acc, 2, 4, dim)
					if err := acc.Embedding(wh, ids, yh); err != nil {
						t.Fatalf("Embedding(16-bit w): %v", err)
					}
					if err := acc.Embedding(wf, ids, yf); err != nil {
						t.Fatal(err)
					}
					checkEqual(t, "Embedding(16-bit w)", down(t, acc, yh), down(t, acc, yf))
				})

				t.Run("rejected", func(t *testing.T) {
					h, _ := up16(t, acc, f, f.rand(r, 6), 2, 3)
					f32 := up(t, acc, randAF32(r, 2, 3))
					y := alloc(t, acc, 2, 3)
					wantErr(t, "Add(16-bit, F32)", acc.Add(h, f32, y), "must be F32")
					wantErr(t, "Add(F32, 16-bit)", acc.Add(f32, h, y), "must be F32")
					wantErr(t, "Add into 16-bit", acc.Add(f32, f32, h), "must be F32")
					wantErr(t, "Upload into 16-bit", acc.Upload(h, randAF32(r, 2, 3)), "must be F32")
					wantErr(t, "Upload16 into F32", acc.Upload16(f32, f.rand(r, 6)), "16-bit")
					wantErr(t, "Upload16 wrong size", acc.Upload16(h, f.rand(r, 5)), "elements")
					if _, err := acc.Alloc16(tensor.F32, 2); err == nil {
						t.Errorf("Alloc16(F32) succeeded")
					}
					// Only w may be 16-bit.
					b := up(t, acc, randAF32(r, 2))
					w := up(t, acc, randAF32(r, 2, 3))
					wantErr(t, "Dense(16-bit x)", acc.Dense(w, h, b, alloc(t, acc, 2, 2)), "must be F32")
					wantErr(t, "BackpropDjdw into 16-bit", acc.BackpropDjdw(f32, alloc(t, acc, 2, 2), h), "must be F32")
					ids := up(t, acc, &array.AF32{V: []float32{0}, Shape: []int{1}})
					wantErr(t, "EmbeddingBackpropDjdw into 16-bit", acc.EmbeddingBackpropDjdw(ids, alloc(t, acc, 1, 3), h), "must be F32")
					acc.Free(h)
				})
			})
		}
	}
}
