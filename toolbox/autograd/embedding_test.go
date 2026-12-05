package autograd

import (
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestEmbeddingGradients checks Backpropagate through an embedding feeding a
// dense layer against central finite differences of the loss
//
//	J = sum_i c[i] * out[i]
//
// with token IDs that repeat, so that rows of the table receive several
// tokens' gradients.
func TestEmbeddingGradients(t *testing.T) {
	const vocabSize, dim, batch, seq = 5, 4, 2, 3

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			ids := Concrete(&array.AF32{Shape: []int{batch, seq}, V: []float32{1, 3, 1, 4, 1, 3}})

			// (2,3) -> (2,3,4) -> (2,12) -> (2,3)
			emb, w := Embedding(ids, vocabSize, dim, r)
			out, wd, bd := DenseLayer(seq*dim, 3, Reshape(emb, batch, seq*dim), r)
			roots := []*Value{out}

			c := make([]float32, tensor.Size(out.Shape))
			for i := range c {
				c[i] = r.Float32()*2 - 1
			}
			loss := func() float64 {
				if err := ForwardEvaluate(acc, roots); err != nil {
					t.Fatalf("ForwardEvaluate: %v", err)
				}
				var j float64
				for i, v := range get(t, out).V {
					j += float64(c[i]) * float64(v)
				}
				return j
			}

			loss()
			setGrad(t, acc, out, c)
			if err := Backpropagate(acc, roots); err != nil {
				t.Fatalf("Backpropagate: %v", err)
			}

			const eps = 1e-3
			for _, check := range []struct {
				name string
				v    *Value
			}{
				{"w", w}, {"wd", wd}, {"bd", bd},
			} {
				got := grad(t, check.v).V
				vals := get(t, check.v).V
				for i := range vals {
					orig := vals[i]
					vals[i] = orig + eps
					set(t, acc, check.v, vals)
					jp := loss()
					vals[i] = orig - eps
					set(t, acc, check.v, vals)
					jm := loss()
					vals[i] = orig
					set(t, acc, check.v, vals)
					want := (jp - jm) / (2 * eps)
					if math.Abs(float64(got[i])-want) > 2e-3+1e-2*math.Abs(want) {
						t.Errorf("%s.DJDY.V[%d] = %v, finite difference gives %v", check.name, i, got[i], want)
					}
				}
			}

			// Rows 0 and 2 are never looked up.
			g := grad(t, w).V
			for _, row := range []int{0, 2} {
				for d := 0; d < dim; d++ {
					if v := g[row*dim+d]; v != 0 {
						t.Errorf("w.DJDY[%d, %d] = %v, want 0 for an unused row", row, d, v)
					}
				}
			}
		})
	}
}

// TestTokenAndPositionEmbeddings builds the input layer of a GPT-style model,
// as in "Build a Large Language Model (From Scratch)" chapter 2: token
// embeddings plus learned position embeddings.  Until Add broadcasts, the
// positions are fed as a (batch, seq) tensor.  It also checks that a table
// used by two lookups gets the sum of their gradients.
func TestTokenAndPositionEmbeddings(t *testing.T) {
	const vocabSize, contextLen, dim, batch, seq = 6, 4, 2, 2, 3

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(2))
			tokIDs := &array.AF32{Shape: []int{batch, seq}, V: []float32{5, 0, 5, 2, 2, 1}}
			posIDs := &array.AF32{Shape: []int{batch, seq}, V: []float32{0, 1, 2, 0, 1, 2}}
			tokEmb, tokW := Embedding(Concrete(tokIDs), vocabSize, dim, r)
			posEmb, posW := Embedding(Concrete(posIDs), contextLen, dim, r)
			// The token table is also looked up a second time, by a lookup
			// whose output is scaled into the loss separately.
			again := EmbeddingFrom(Concrete(&array.AF32{Shape: []int{1}, V: []float32{5}}), tokW)
			x := Add(tokEmb, posEmb)
			roots := []*Value{x, again}

			if err := ForwardEvaluate(acc, roots); err != nil {
				t.Fatalf("ForwardEvaluate: %v", err)
			}
			got := get(t, x).V
			for k := 0; k < batch*seq; k++ {
				tok, pos := int(tokIDs.V[k]), int(posIDs.V[k])
				for d := 0; d < dim; d++ {
					want := tokW.Init.V[tok*dim+d] + posW.Init.V[pos*dim+d]
					if got[k*dim+d] != want {
						t.Errorf("x[%d, %d] = %v, want %v", k, d, got[k*dim+d], want)
					}
				}
			}

			// dJ/dx = 1 everywhere, and dJ/dagain = 10.
			setGrad(t, acc, x, constant(batch*seq*dim, 1))
			setGrad(t, acc, again, constant(dim, 10))
			if err := Backpropagate(acc, roots); err != nil {
				t.Fatalf("Backpropagate: %v", err)
			}
			// Each table row's gradient counts how many tokens used it.
			wantTok := []float32{1, 1, 2, 0, 0, 2 + 10}
			wantPos := []float32{2, 2, 2, 0}
			for _, c := range []struct {
				name string
				w    *Value
				want []float32
			}{
				{"tokW", tokW, wantTok}, {"posW", posW, wantPos},
			} {
				g := grad(t, c.w).V
				for i, v := range g {
					if want := c.want[i/dim]; v != want {
						t.Errorf("%s.DJDY.V[%d] = %v, want %v", c.name, i, v, want)
					}
				}
			}
		})
	}
}

func TestEmbeddingIDsGradientRejected(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			ids := Concrete(&array.AF32{Shape: []int{2}, V: []float32{0, 1}})
			ids.RequiresGrad = true
			out, _ := Embedding(ids, 3, 2, rand.New(rand.NewSource(3)))
			roots := []*Value{out}
			if err := ForwardEvaluate(acc, roots); err != nil {
				t.Fatalf("ForwardEvaluate: %v", err)
			}
			setGrad(t, acc, out, constant(4, 1))
			err := Backpropagate(acc, roots)
			if err == nil || !strings.Contains(err.Error(), "token IDs") {
				t.Errorf("Backpropagate = %v, want an error about token IDs", err)
			}
		})
	}
}

func TestEmbeddingFromRejectsBadTable(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Errorf("EmbeddingFrom with a rank-1 table didn't panic")
		}
	}()
	EmbeddingFrom(Concrete(array.MakeAF32(2)), Parameter(array.MakeAF32(5)))
}
