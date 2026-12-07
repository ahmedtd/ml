package toolbox

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

func TestReshape(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			x := randAF32(r, 4, 6)
			a := up(t, acc, x)

			// Softmax over rows of 6, then of 4, through the same storage:
			// the second must not reuse anything set up for the first.
			y := up(t, acc, array.MakeAF32(4, 6))
			defer acc.Free(y)
			if err := acc.Softmax(a, y); err != nil {
				t.Fatal(err)
			}
			checkSoftmax(t, down(t, acc, y), x.V, 6)

			b, err := acc.Reshape(a, 6, 4)
			if err != nil {
				t.Fatal(err)
			}
			defer acc.Free(b)
			if got := b.Shape(); !slices.Equal(got, []int{6, 4}) {
				t.Errorf("shape %v, want [6 4]", got)
			}
			if got := down(t, acc, b); !slices.Equal(got.V, x.V) {
				t.Error("contents changed")
			}
			z, err := acc.Reshape(y, 6, 4)
			if err != nil {
				t.Fatal(err)
			}
			y = z
			if err := acc.Softmax(b, y); err != nil {
				t.Fatal(err)
			}
			checkSoftmax(t, down(t, acc, y), x.V, 4)

			if err := acc.Softmax(a, y); err == nil {
				t.Error("the reshaped-away handle still works")
			}
			if _, err := acc.Reshape(b, 5, 5); err == nil {
				t.Error("reshaping to a different size succeeded")
			}

			// 16-bit tensors keep their dtype.
			h, err := acc.Alloc16(tensor.BF16, 2, 3)
			if err != nil {
				t.Fatal(err)
			}
			if err := acc.Upload16(h, []uint16{0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0}); err != nil {
				t.Fatal(err)
			}
			h, err = acc.Reshape(h, 3, 2)
			if err != nil {
				t.Fatal(err)
			}
			defer acc.Free(h)
			if h.DType() != tensor.BF16 {
				t.Errorf("dtype %v, want BF16", h.DType())
			}
			if got := down(t, acc, h); !slices.Equal(got.V, []float32{1, 2, 3, 4, 5, 6}) {
				t.Errorf("16-bit contents %v", got.V)
			}
		})
	}
}

// checkSoftmax checks y against softmax over rows of n elements of x.
func checkSoftmax(t *testing.T, y *array.AF32, x []float32, n int) {
	t.Helper()
	for row := 0; row < len(x); row += n {
		var sum float64
		for _, v := range x[row : row+n] {
			sum += math.Exp(float64(v))
		}
		for i := row; i < row+n; i++ {
			if want := math.Exp(float64(x[i])) / sum; math.Abs(float64(y.V[i])-want) > 1e-6 {
				t.Fatalf("y[%d] = %v, want %v (rows of %d)", i, y.V[i], want, n)
			}
		}
	}
}
