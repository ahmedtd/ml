package autograd

import (
	"fmt"
	"slices"
)

// Slice constructs an OpSlice node: the block of x of length n along axis,
// starting at start.  For example, Slice(qkv, 1, D, D) takes the middle third
// of the columns of a (T, 3D) tensor.
func Slice(x *Value, axis, start, n int) *Value {
	if axis < 0 || axis >= len(x.Shape) || start < 0 || n < 0 || start+n > x.Shape[axis] {
		panic(fmt.Sprintf("Slice: block [%d, %d) along axis %d is out of range for shape %v", start, start+n, axis, x.Shape))
	}
	shape := slices.Clone(x.Shape)
	shape[axis] = n
	return &Value{
		Op:    OpSlice,
		X:     []*Value{x},
		Shape: shape,
		Axis:  axis,
		Start: start,
	}
}

// Split cuts x along axis into consecutive blocks of the given sizes, which
// must add up to x's length along axis.
func Split(x *Value, axis int, sizes ...int) []*Value {
	out := make([]*Value, len(sizes))
	start := 0
	for i, n := range sizes {
		out[i] = Slice(x, axis, start, n)
		start += n
	}
	if start != x.Shape[axis] {
		panic(fmt.Sprintf("Split: sizes %v add up to %d, but axis %d of %v has length %d", sizes, start, axis, x.Shape, x.Shape[axis]))
	}
	return out
}

// Concat constructs an OpConcat node: xs joined along axis.  They must have
// the same shape except along axis.  An input may appear more than once.
func Concat(axis int, xs ...*Value) *Value {
	if len(xs) == 0 {
		panic("Concat: no inputs")
	}
	shape := slices.Clone(xs[0].Shape)
	if axis < 0 || axis >= len(shape) {
		panic(fmt.Sprintf("Concat: axis %d is out of range for shape %v", axis, shape))
	}
	shape[axis] = 0
	for _, x := range xs {
		want := slices.Clone(shape)
		want[axis] = x.Shape[axis]
		if len(x.Shape) != len(shape) || !slices.Equal(x.Shape, want) {
			panic(fmt.Sprintf("Concat: shapes %v and %v differ off axis %d", xs[0].Shape, x.Shape, axis))
		}
		shape[axis] += x.Shape[axis]
	}
	return &Value{
		Op:    OpConcat,
		X:     slices.Clone(xs),
		Shape: shape,
		Axis:  axis,
	}
}
