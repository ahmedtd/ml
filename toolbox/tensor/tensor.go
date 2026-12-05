// Package tensor defines the handle type for tensors stored by an
// accelerator (see toolbox.Accelerator), and shape-checking helpers for
// accelerator implementations.
package tensor

import (
	"fmt"
	"slices"
)

// Tensor is a dense float32 tensor stored by an accelerator, for example in
// GPU memory.  Its contents are only reachable through the accelerator that
// allocated it, and it may only be passed to that accelerator.
type Tensor interface {
	// Shape returns the tensor's dimensions.  The caller must not modify
	// the returned slice.
	Shape() []int
}

// Size returns the number of elements in a tensor of the given shape.
func Size(shape []int) int {
	n := 1
	for _, s := range shape {
		n *= s
	}
	return n
}

// CheckShape verifies that t has exactly the given shape.  name is used in
// the error message.
func CheckShape(name string, t Tensor, shape ...int) error {
	if !slices.Equal(t.Shape(), shape) {
		return fmt.Errorf("%s has shape %v, want %v", name, t.Shape(), shape)
	}
	return nil
}

// CheckRank verifies that t has the given rank.  name is used in the error
// message.
func CheckRank(name string, t Tensor, rank int) error {
	if len(t.Shape()) != rank {
		return fmt.Errorf("%s must be rank %d, got shape %v", name, rank, t.Shape())
	}
	return nil
}

// CheckSameSize verifies that a and b have the same number of elements.
func CheckSameSize(aName string, a Tensor, bName string, b Tensor) error {
	if Size(a.Shape()) != Size(b.Shape()) {
		return fmt.Errorf("%s has shape %v but %s has shape %v; want the same number of elements", aName, a.Shape(), bName, b.Shape())
	}
	return nil
}

// CheckValidShape verifies that shape has no negative dimensions.
func CheckValidShape(shape []int) error {
	for _, s := range shape {
		if s < 0 {
			return fmt.Errorf("invalid shape %v", shape)
		}
	}
	return nil
}

// EmbeddingShapes validates the shapes for an embedding lookup: a table w
// (vocabSize, dim), token IDs ids of any shape with n elements, and an output
// or output gradient y of shape ids.Shape ++ [dim].  yName is used in the
// error message, as is wName for w.
func EmbeddingShapes(wName string, w, ids Tensor, yName string, y Tensor) (vocabSize, dim, n int, err error) {
	if err := CheckRank(wName, w, 2); err != nil {
		return 0, 0, 0, err
	}
	vocabSize, dim = w.Shape()[0], w.Shape()[1]
	if err := CheckShape(yName, y, append(slices.Clone(ids.Shape()), dim)...); err != nil {
		return 0, 0, 0, err
	}
	return vocabSize, dim, Size(ids.Shape()), nil
}
