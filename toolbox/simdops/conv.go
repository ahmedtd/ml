package simdops

import (
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
)

// The convolutions are computed directly, without materializing an im2col
// matrix.  Because activations are NHWC and weights are (Cout, KH, KW, Cin),
// each (output pixel, kernel tap) pair touches a contiguous run of Cin
// elements in both the input and the weights, which the inner loops walk.

// Conv2D computes a 2D convolution plus bias.  See toolbox.Accelerator.
func (Accelerator) Conv2D(w, x, b, y *array.AF32, p conv.Params) error {
	g, err := conv.NewGeometry("x", x, "w", w, p)
	if err != nil {
		return err
	}
	if err := array.CheckShape("b", b, g.Cout); err != nil {
		return err
	}
	if err := array.CheckShape("y", y, g.OutputShape()...); err != nil {
		return err
	}

	for n := range g.N {
		for oh := range g.OH {
			for ow := range g.OW {
				yRow := y.V[((n*g.OH+oh)*g.OW+ow)*g.Cout:][:g.Cout]
				copy(yRow, b.V)
				forEachTap(g, n, oh, ow, func(kh, kw, xOff int) {
					xRow := x.V[xOff : xOff+g.Cin]
					for co := range yRow {
						wRow := w.V[((co*g.KH+kh)*g.KW+kw)*g.Cin:][:g.Cin]
						yRow[co] += denseDot2SIMD(wRow, xRow)
					}
				})
			}
		}
	}
	return nil
}

// Conv2DBackpropDjdw computes the gradient of the loss with respect to a
// convolution's weights.  See toolbox.Accelerator.
func (Accelerator) Conv2DBackpropDjdw(x, djdy, djdw *array.AF32, p conv.Params) error {
	g, err := conv.NewGeometry("x", x, "djdw", djdw, p)
	if err != nil {
		return err
	}
	if err := array.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}

	clear(djdw.V)
	for n := range g.N {
		for oh := range g.OH {
			for ow := range g.OW {
				gRow := djdy.V[((n*g.OH+oh)*g.OW+ow)*g.Cout:][:g.Cout]
				forEachTap(g, n, oh, ow, func(kh, kw, xOff int) {
					xRow := x.V[xOff : xOff+g.Cin]
					for co, gv := range gRow {
						axpy(djdw.V[((co*g.KH+kh)*g.KW+kw)*g.Cin:][:g.Cin], gv, xRow)
					}
				})
			}
		}
	}
	return nil
}

// Conv2DBackpropDjdx computes the gradient of the loss with respect to a
// convolution's input.  See toolbox.Accelerator.
func (Accelerator) Conv2DBackpropDjdx(djdy, w, djdx *array.AF32, p conv.Params) error {
	g, err := conv.NewGeometry("djdx", djdx, "w", w, p)
	if err != nil {
		return err
	}
	if err := array.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}

	// Scatter each output gradient back onto the input pixels it was computed
	// from.  (The GPU instead gathers, to avoid write conflicts.)
	clear(djdx.V)
	for n := range g.N {
		for oh := range g.OH {
			for ow := range g.OW {
				gRow := djdy.V[((n*g.OH+oh)*g.OW+ow)*g.Cout:][:g.Cout]
				forEachTap(g, n, oh, ow, func(kh, kw, xOff int) {
					dxRow := djdx.V[xOff : xOff+g.Cin]
					for co, gv := range gRow {
						axpy(dxRow, gv, w.V[((co*g.KH+kh)*g.KW+kw)*g.Cin:][:g.Cin])
					}
				})
			}
		}
	}
	return nil
}

// forEachTap calls f for each kernel tap (kh, kw) of output pixel (n, oh, ow)
// that lands inside the input (taps in the padding contribute nothing).  xOff
// is the offset of the input pixel's channel vector in the NHWC input.
func forEachTap(g conv.Geometry, n, oh, ow int, f func(kh, kw, xOff int)) {
	for kh := range g.KH {
		ih := oh*g.StrideH - g.PadH + kh
		if ih < 0 || ih >= g.H {
			continue
		}
		for kw := range g.KW {
			iw := ow*g.StrideW - g.PadW + kw
			if iw < 0 || iw >= g.W {
				continue
			}
			f(kh, kw, ((n*g.H+ih)*g.W+iw)*g.Cin)
		}
	}
}

// axpy computes dst += a * x.  dst and x must have the same length.
func axpy(dst []float32, a float32, x []float32) {
	x = x[:len(dst)]
	for i := range dst {
		dst[i] += a * x[i]
	}
}
