package toolbox

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
)

// TestEmbedding checks Embedding and EmbeddingBackpropDjdw against a host
// reference, with rank-2 IDs that repeat and include every kind of invalid
// ID.
func TestEmbedding(t *testing.T) {
	const vocabSize, dim = 7, 5
	r := rand.New(rand.NewSource(5))
	w := randAF32(r, vocabSize, dim)
	ids := &array.AF32{
		Shape: []int{3, 4},
		V: []float32{
			3, 0, 3, 6,
			-1, 7, 2.5, float32(math.NaN()),
			3, 6, 1, 1,
		},
	}
	valid := func(id float32) bool {
		return id >= 0 && id < vocabSize && id == float32(math.Floor(float64(id)))
	}
	djdy := randAF32(r, 3, 4, dim)
	prior := randAF32(r, vocabSize, dim)

	wantY := array.MakeAF32(3, 4, dim)
	wantDjdw, absSum := startFrom(prior)
	for k, id := range ids.V {
		if !valid(id) {
			continue
		}
		row := int(id)
		copy(wantY.V[k*dim:(k+1)*dim], w.V[row*dim:(row+1)*dim])
		for d := 0; d < dim; d++ {
			g := float64(djdy.V[k*dim+d])
			wantDjdw[row*dim+d] += g
			absSum[row*dim+d] += math.Abs(g)
		}
	}

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			idsT := up(t, acc, ids)
			// Start y nonzero, to check that invalid IDs overwrite it.
			yT := up(t, acc, filled(42, 3, 4, dim))
			if err := acc.Embedding(up(t, acc, w), idsT, yT); err != nil {
				t.Fatalf("Embedding: %v", err)
			}
			if got := down(t, acc, yT); !slices.Equal(got.V, wantY.V) {
				t.Errorf("y = %v, want %v", got.V, wantY.V)
			}

			djdwT := up(t, acc, prior)
			if err := acc.EmbeddingBackpropDjdw(idsT, up(t, acc, djdy), djdwT); err != nil {
				t.Fatalf("EmbeddingBackpropDjdw: %v", err)
			}
			checkClose(t, "djdw", down(t, acc, djdwT), wantDjdw, absSum)
		})
	}
}

func TestEmbeddingEmpty(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			alloc := func(shape ...int) Tensor {
				tt, err := acc.Alloc(shape...)
				if err != nil {
					t.Fatalf("Alloc(%v): %v", shape, err)
				}
				return tt
			}

			// No tokens.
			w := up(t, acc, filled(1, 4, 3))
			ids := alloc(0)
			y := alloc(0, 3)
			if err := acc.Embedding(w, ids, y); err != nil {
				t.Errorf("Embedding with no tokens: %v", err)
			}
			if err := acc.EmbeddingBackpropDjdw(ids, y, w); err != nil {
				t.Errorf("EmbeddingBackpropDjdw with no tokens: %v", err)
			}

			// An empty vocabulary: every ID is invalid.
			w = alloc(0, 3)
			ids = up(t, acc, filled(0, 2))
			y = up(t, acc, filled(42, 2, 3))
			if err := acc.Embedding(w, ids, y); err != nil {
				t.Fatalf("Embedding with no vocabulary: %v", err)
			}
			if got := down(t, acc, y); !slices.Equal(got.V, make([]float32, 6)) {
				t.Errorf("y = %v, want zeros", got.V)
			}
			if err := acc.EmbeddingBackpropDjdw(ids, y, w); err != nil {
				t.Errorf("EmbeddingBackpropDjdw with no vocabulary: %v", err)
			}
		})
	}
}

func TestEmbeddingShapeErrors(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			alloc := func(shape ...int) Tensor { return up(t, acc, array.MakeAF32(shape...)) }
			for _, c := range []struct {
				name      string
				w, ids, y []int
			}{
				{"rank-1 table", []int{5}, []int{3}, []int{3, 5}},
				{"rank-3 table", []int{5, 2, 2}, []int{3}, []int{3, 2, 2}},
				{"wrong dim", []int{5, 4}, []int{3}, []int{3, 3}},
				{"wrong token count", []int{5, 4}, []int{3}, []int{2, 4}},
				{"flattened output", []int{5, 4}, []int{2, 3}, []int{6, 4}},
				{"missing dim", []int{5, 4}, []int{3}, []int{3}},
			} {
				if err := acc.Embedding(alloc(c.w...), alloc(c.ids...), alloc(c.y...)); err == nil {
					t.Errorf("%s: Embedding succeeded, want error", c.name)
				}
				if err := acc.EmbeddingBackpropDjdw(alloc(c.ids...), alloc(c.y...), alloc(c.w...)); err == nil {
					t.Errorf("%s: EmbeddingBackpropDjdw succeeded, want error", c.name)
				}
			}
		})
	}
}
