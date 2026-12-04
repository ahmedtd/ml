// Package conv holds the parameters and shape logic for 2D convolutions,
// shared by the Accelerator implementations.
//
// Layouts:
//   - Activations are NHWC: (Batch, Height, Width, Channels), channels
//     contiguous.
//   - Weights are (OutChannels, KernelHeight, KernelWidth, InChannels).  This
//     is the dense layer's (OutputSize, InputSize) layout with InputSize =
//     KernelHeight*KernelWidth*InChannels.
//   - Biases are (OutChannels).
package conv

import (
	"fmt"
	"slices"
)

// Params configures a 2D convolution.
type Params struct {
	// StrideH and StrideW are the steps between adjacent output positions,
	// in input pixels.  Must be at least 1.
	StrideH, StrideW int

	// PadH and PadW are the number of zero rows (columns) implicitly added
	// to both the top and bottom (left and right) of the input.
	PadH, PadW int
}

// Unit is a convolution with stride 1 and no padding.
var Unit = Params{StrideH: 1, StrideW: 1}

// Same returns stride-1 params that pad an odd kernel so that the output has
// the same height and width as the input.
func Same(kh, kw int) Params {
	return Params{StrideH: 1, StrideW: 1, PadH: kh / 2, PadW: kw / 2}
}

// OutputSize returns the output height and width of a convolution over an
// h x w input with a kh x kw kernel.  The results are <= 0 if the kernel
// doesn't fit.
func (p Params) OutputSize(h, w, kh, kw int) (oh, ow int) {
	if p.StrideH < 1 || p.StrideW < 1 {
		return 0, 0
	}
	oh = floorDiv(h+2*p.PadH-kh, p.StrideH) + 1
	ow = floorDiv(w+2*p.PadW-kw, p.StrideW) + 1
	return oh, ow
}

func floorDiv(a, b int) int {
	q := a / b
	if a%b != 0 && a < 0 {
		q--
	}
	return q
}

// Geometry is the full set of sizes describing one convolution.
type Geometry struct {
	Params
	N, H, W, Cin int // input
	KH, KW, Cout int // kernel
	OH, OW       int // output
}

// NewGeometry validates an input-shaped tensor shape x (N, H, W, Cin) and a
// weight-shaped tensor shape w (Cout, KH, KW, Cin) against p, and returns the
// resulting geometry.  xName and wName are used in error messages.
func NewGeometry(xName string, x []int, wName string, w []int, p Params) (Geometry, error) {
	if p.StrideH < 1 || p.StrideW < 1 {
		return Geometry{}, fmt.Errorf("conv strides must be >= 1, got (%d, %d)", p.StrideH, p.StrideW)
	}
	if p.PadH < 0 || p.PadW < 0 {
		return Geometry{}, fmt.Errorf("conv padding must be >= 0, got (%d, %d)", p.PadH, p.PadW)
	}
	if len(x) != 4 {
		return Geometry{}, fmt.Errorf("%s must be rank 4 (N, H, W, C), got shape %v", xName, x)
	}
	if len(w) != 4 {
		return Geometry{}, fmt.Errorf("%s must be rank 4 (Cout, KH, KW, Cin), got shape %v", wName, w)
	}
	if slices.Min(x) < 0 || slices.Min(w) < 0 {
		return Geometry{}, fmt.Errorf("%s %v and %s %v must not have negative dimensions", xName, x, wName, w)
	}
	g := Geometry{
		Params: p,
		N:      x[0], H: x[1], W: x[2], Cin: x[3],
		Cout: w[0], KH: w[1], KW: w[2],
	}
	if w[3] != g.Cin {
		return Geometry{}, fmt.Errorf("%s has shape %v, but %s has %d input channels", wName, w, xName, g.Cin)
	}
	g.OH, g.OW = p.OutputSize(g.H, g.W, g.KH, g.KW)
	if g.OH < 1 || g.OW < 1 {
		return Geometry{}, fmt.Errorf("%dx%d kernel with %+v doesn't fit in %dx%d input", g.KH, g.KW, p, g.H, g.W)
	}
	return g, nil
}

// OutputShape is the shape of the convolution's output, (N, OH, OW, Cout).
func (g Geometry) OutputShape() []int {
	return []int{g.N, g.OH, g.OW, g.Cout}
}

// K is the length of one unrolled input patch, KH*KW*Cin.  It is the inner
// dimension of the matrix product that the convolution is equivalent to.
func (g Geometry) K() int {
	return g.KH * g.KW * g.Cin
}
