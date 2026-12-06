// Package matmul holds the parameters and shape logic for batched matrix
// products, shared by the Accelerator implementations.
//
// A batched product multiplies matching matrices from two stacks:
//
//	y[b, i, j] = Scale * sum_k A[b, i, k] * B[b, k, j]   (+ y[b, i, j] if Accumulate)
//
// where A is a, or a's last two axes transposed if TransA, and likewise B for
// b.  Shapes, with any number (including zero) of leading batch dimensions,
// which must be the same for a, b, and y:
//   - a: (..., M, K), or (..., K, M) if TransA
//   - b: (..., K, N), or (..., N, K) if TransB
//   - y: (..., M, N)
//
// Attention uses both forms: scores = Q Kᵀ (TransB, Scale 1/√d) and
// out = P V.
package matmul

import (
	"fmt"
	"slices"
)

// Params configures a batched matrix product.
type Params struct {
	// TransA and TransB select whether a and b are stored transposed.
	TransA, TransB bool

	// Scale multiplies the product.  0 is treated as 1, so that the zero
	// Params is a plain product.
	Scale float32

	// Accumulate adds the product into y instead of overwriting it, as the
	// gradient operations do.
	Accumulate bool
}

// EffectiveScale returns Scale, with 0 replaced by 1.
func (p Params) EffectiveScale() float32 {
	if p.Scale == 0 {
		return 1
	}
	return p.Scale
}

// Geometry is the set of sizes describing one batched product.
type Geometry struct {
	Params

	// Batch is the product of the leading batch dimensions.
	Batch int

	M, K, N int
}

// NewGeometry validates the shapes of a, b, and y against p.  The names are
// used in error messages.
func NewGeometry(aName string, a []int, bName string, b []int, yName string, y []int, p Params) (Geometry, error) {
	for _, s := range []struct {
		name  string
		shape []int
	}{{aName, a}, {bName, b}, {yName, y}} {
		if len(s.shape) < 2 {
			return Geometry{}, fmt.Errorf("%s must have rank at least 2, got shape %v", s.name, s.shape)
		}
		if slices.Min(s.shape) < 0 {
			return Geometry{}, fmt.Errorf("%s has negative dimensions: %v", s.name, s.shape)
		}
	}
	batchShape := a[:len(a)-2]
	if !slices.Equal(b[:len(b)-2], batchShape) || !slices.Equal(y[:len(y)-2], batchShape) {
		return Geometry{}, fmt.Errorf("batch dimensions differ: %s %v, %s %v, %s %v", aName, a, bName, b, yName, y)
	}

	g := Geometry{Params: p, Batch: 1}
	for _, d := range batchShape {
		g.Batch *= d
	}

	ar, ac := a[len(a)-2], a[len(a)-1]
	g.M, g.K = ar, ac
	if p.TransA {
		g.M, g.K = ac, ar
	}
	br, bc := b[len(b)-2], b[len(b)-1]
	bk, bn := br, bc
	if p.TransB {
		bk, bn = bc, br
	}
	if bk != g.K {
		return Geometry{}, fmt.Errorf("inner dimensions differ: %s %v (TransA %v) has K=%d, %s %v (TransB %v) has K=%d", aName, a, p.TransA, g.K, bName, b, p.TransB, bk)
	}
	g.N = bn
	if y[len(y)-2] != g.M || y[len(y)-1] != g.N {
		return Geometry{}, fmt.Errorf("%s has shape %v, want (..., %d, %d)", yName, y, g.M, g.N)
	}
	return g, nil
}

// AIndex returns the offset of A[b, i, k] in a's storage.
func (g Geometry) AIndex(b, i, k int) int {
	if g.TransA {
		return (b*g.K+k)*g.M + i
	}
	return (b*g.M+i)*g.K + k
}

// BIndex returns the offset of B[b, k, j] in b's storage.
func (g Geometry) BIndex(b, k, j int) int {
	if g.TransB {
		return (b*g.N+j)*g.K + k
	}
	return (b*g.K+k)*g.N + j
}

// YIndex returns the offset of y[b, i, j] in y's storage.
func (g Geometry) YIndex(b, i, j int) int {
	return (b*g.M+i)*g.N + j
}
