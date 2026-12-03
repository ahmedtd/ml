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

	"github.com/ahmedtd/ml/toolbox/array"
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

// NewGeometry validates the input-shaped tensor x (N, H, W, Cin) and the
// weight-shaped tensor w (Cout, KH, KW, Cin) against p, and returns the
// resulting geometry.  xName and wName are used in error messages.
func NewGeometry(xName string, x *array.AF32, wName string, w *array.AF32, p Params) (Geometry, error) {
	if p.StrideH < 1 || p.StrideW < 1 {
		return Geometry{}, fmt.Errorf("conv strides must be >= 1, got (%d, %d)", p.StrideH, p.StrideW)
	}
	if p.PadH < 0 || p.PadW < 0 {
		return Geometry{}, fmt.Errorf("conv padding must be >= 0, got (%d, %d)", p.PadH, p.PadW)
	}
	if err := array.CheckRank(xName, x, 4); err != nil {
		return Geometry{}, err
	}
	if err := array.CheckRank(wName, w, 4); err != nil {
		return Geometry{}, err
	}
	g := Geometry{
		Params: p,
		N:      x.Shape[0], H: x.Shape[1], W: x.Shape[2], Cin: x.Shape[3],
		Cout: w.Shape[0], KH: w.Shape[1], KW: w.Shape[2],
	}
	if w.Shape[3] != g.Cin {
		return Geometry{}, fmt.Errorf("%s has shape %v, but %s has %d input channels", wName, w.Shape, xName, g.Cin)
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
