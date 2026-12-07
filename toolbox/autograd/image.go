package autograd

import (
	"fmt"
)

// GroupNorm is group normalization over an image x (N, H, W, C), as in
// PyTorch's nn.GroupNorm: the channels are split into groups contiguous
// groups, and each group of each image is normalized over its pixels and
// channels together, then scaled by w and shifted by b, both (C).
//
// It's built from existing ops: the groups are moved to their own axis,
// normalized as rows, and moved back.
func GroupNorm(x *Value, groups int, w, b *Value, eps float32) *Value {
	if len(x.Shape) != 4 {
		panic(fmt.Sprintf("GroupNorm: x has shape %v, want (N, H, W, C)", x.Shape))
	}
	N, H, W, C := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	if groups < 1 || C%groups != 0 {
		panic(fmt.Sprintf("GroupNorm: %d channels don't split into %d groups", C, groups))
	}
	cg := C / groups
	// (N, H*W, G, Cg) -> (N, G, H*W, Cg), flattened to rows of a group.
	g := Reshape(Permute(Reshape(x, N, H*W, groups, cg), 0, 2, 1, 3), N, groups, H*W*cg)
	g = Normalize(g, eps, true)
	y := Reshape(Permute(Reshape(g, N, groups, H*W, cg), 0, 2, 1, 3), N, H, W, C)
	return Add(Mul(y, w), b)
}

// Upsample2x doubles the height and width of an image x (N, H, W, C) by
// repeating each pixel in a 2x2 block (nearest-neighbor upsampling).
func Upsample2x(x *Value) *Value {
	if len(x.Shape) != 4 {
		panic(fmt.Sprintf("Upsample2x: x has shape %v, want (N, H, W, C)", x.Shape))
	}
	N, H, W, C := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	// Repeat each pixel along a new axis after W, which merges into W as
	// 2W: (N, H, W, 2, C) -> (N, H, 2W, C).
	cols := Reshape(x, N, H, W, 1, C)
	cols = Reshape(Concat(3, cols, cols), N, H, 1, 2*W, C)
	// Then each row, likewise: (N, H, 2, 2W, C) -> (N, 2H, 2W, C).
	return Reshape(Concat(2, cols, cols), N, 2*H, 2*W, C)
}
