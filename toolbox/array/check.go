package array

import (
	"fmt"
	"slices"
)

// CheckRank verifies that t has the given rank and that its storage matches
// its shape.  name is used in the error message.
func CheckRank(name string, t *AF32, rank int) error {
	if len(t.Shape) != rank {
		return fmt.Errorf("%s must be rank %d, got shape %v", name, rank, t.Shape)
	}
	return CheckStorage(name, t)
}

// CheckShape verifies that t has exactly the given shape and that its storage
// matches its shape.  name is used in the error message.
func CheckShape(name string, t *AF32, shape ...int) error {
	if !slices.Equal(t.Shape, shape) {
		return fmt.Errorf("%s has shape %v, want %v", name, t.Shape, shape)
	}
	return CheckStorage(name, t)
}

// CheckStorage verifies that t's storage length matches its shape.  name is
// used in the error message.
func CheckStorage(name string, t *AF32) error {
	n := 1
	for _, s := range t.Shape {
		if s < 0 {
			return fmt.Errorf("%s has invalid shape %v", name, t.Shape)
		}
		n *= s
	}
	if n != len(t.V) {
		return fmt.Errorf("%s has shape %v (%d elements) but storage of length %d", name, t.Shape, n, len(t.V))
	}
	return nil
}
