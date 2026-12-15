package zimage

import (
	"errors"
	"testing"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/toolbox/array"
)

func TestGuided(t *testing.T) {
	constant := func(v ...float32) flux.Velocity {
		return func(x *array.AF32, sigma float32) (*array.AF32, error) {
			out := array.MakeAF32(len(v))
			copy(out.V, v)
			return out, nil
		}
	}
	x := array.MakeAF32(3)
	got, err := Guided(constant(1, 2, 3), constant(0, 4, 3), 4)(x, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	// uncond + 4*(cond - uncond)
	for i, want := range []float32{4, -4, 3} {
		if got.V[i] != want {
			t.Errorf("Guided()[%d] = %g, want %g", i, got.V[i], want)
		}
	}

	failing := func(x *array.AF32, sigma float32) (*array.AF32, error) { return nil, errors.New("boom") }
	if _, err := Guided(constant(1), failing, 4)(x, 0.5); err == nil {
		t.Error("Guided with a failing uncond succeeded")
	}
	if _, err := Guided(constant(1), constant(1, 2), 4)(x, 0.5); err == nil {
		t.Error("Guided with mismatched shapes succeeded")
	}
}
