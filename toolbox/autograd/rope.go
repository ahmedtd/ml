package autograd

import (
	"fmt"
	"math"
	"slices"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Rope constructs an OpRope node, which applies rotary position embeddings
// to x (Batch..., T, H, D): it rotates each adjacent pair of features of each
// head by an angle per position and pair, given by cos and sin (T, D/2),
// which are usually from RopeAngles.  See toolbox.Accelerator.Rope.
func Rope(x, cos, sin *Value) *Value {
	r := len(x.Shape)
	if r < 3 || x.Shape[r-1]%2 != 0 {
		panic(fmt.Sprintf("Rope: x has shape %v, want (batch..., T, H, D) with D even", x.Shape))
	}
	want := []int{x.Shape[r-3], x.Shape[r-1] / 2}
	if !slices.Equal(cos.Shape, want) || !slices.Equal(sin.Shape, want) {
		panic(fmt.Sprintf("Rope: cos and sin have shapes %v and %v, want %v", cos.Shape, sin.Shape, want))
	}
	return &Value{
		Op:    OpRope,
		X:     []*Value{x, cos, sin},
		Shape: slices.Clone(x.Shape),
	}
}

// RopeAngles computes the cos and sin tables for Rope from angles (T, P),
// computing in float64 and rounding the results to float32.
func RopeAngles(angles []float64, shape ...int) (cos, sin *Value) {
	if len(shape) != 2 || tensor.Size(shape) != len(angles) {
		panic(fmt.Sprintf("RopeAngles: %d angles for shape %v", len(angles), shape))
	}
	c, s := array.MakeAF32(shape...), array.MakeAF32(shape...)
	for i, a := range angles {
		c.V[i], s.V[i] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	return Concrete(c), Concrete(s)
}
