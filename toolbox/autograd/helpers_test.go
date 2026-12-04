package autograd

import (
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// get downloads v's value.
func get(t testing.TB, v *Value) *array.AF32 {
	t.Helper()
	a := &array.AF32{V: make([]float32, tensor.Size(v.Shape)), Shape: slices.Clone(v.Shape)}
	if err := v.Get(a); err != nil {
		t.Fatalf("Get: %v", err)
	}
	return a
}

// grad downloads v's gradient.
func grad(t testing.TB, v *Value) *array.AF32 {
	t.Helper()
	a := &array.AF32{V: make([]float32, tensor.Size(v.Shape)), Shape: slices.Clone(v.Shape)}
	if err := v.GetGrad(a); err != nil {
		t.Fatalf("GetGrad: %v", err)
	}
	return a
}

// set uploads vals into v's value.
func set(t testing.TB, acc toolbox.Accelerator, v *Value, vals []float32) {
	t.Helper()
	if err := v.Set(acc, &array.AF32{V: vals, Shape: slices.Clone(v.Shape)}); err != nil {
		t.Fatalf("Set: %v", err)
	}
}

// setGrad uploads vals into v's gradient, as a loss function would fill in a
// root's gradient before Backpropagate.
func setGrad(t testing.TB, acc toolbox.Accelerator, v *Value, vals []float32) {
	t.Helper()
	if err := Allocate(acc, []*Value{v}); err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	if err := acc.Upload(v.DJDY, &array.AF32{V: vals, Shape: slices.Clone(v.Shape)}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
}

// constant returns n copies of v.
func constant(n int, v float32) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = v
	}
	return s
}
