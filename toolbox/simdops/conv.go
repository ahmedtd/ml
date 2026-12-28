package simdops

import (
	"runtime"
	"sync"

	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// The convolutions are computed directly, without materializing an im2col
// matrix.  Because activations are NHWC and weights are (Cout, KH, KW, Cin),
// each (output pixel, kernel tap) pair touches a contiguous run of Cin
// elements in both the input and the weights, which the inner loops walk.

// Conv2D computes a 2D convolution plus bias.  See toolbox.Accelerator.
func (Accelerator) Conv2D(wt, xt, bt, yt tensor.Tensor, p conv.Params) error {
	h, err := hosts([]string{"w", "x", "b", "y"}, wt, xt, bt, yt)
	if err != nil {
		return err
	}
	w, x, b, y := h[0], h[1], h[2], h[3]
	g, err := conv.NewGeometry("x", x.Shape, "w", w.Shape, p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", bt, g.Cout); err != nil {
		return err
	}
	if err := tensor.CheckShape("y", yt, g.OutputShape()...); err != nil {
		return err
	}

	// The output pixels are independent, so they're computed in parallel.
	pixels := g.N * g.OH * g.OW
	workers := min(pixels, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for k := range workers {
		wg.Go(func() {
			for i := k * pixels / workers; i < (k+1)*pixels/workers; i++ {
				yRow := y.V[i*g.Cout:][:g.Cout]
				copy(yRow, b.V)
				forEachTap(g, i/(g.OH*g.OW), i/g.OW%g.OH, i%g.OW, func(kh, kw, xOff int) {
					xRow := x.V[xOff : xOff+g.Cin]
					for co := range yRow {
						wRow := w.V[((co*g.KH+kh)*g.KW+kw)*g.Cin:][:g.Cin]
						yRow[co] += denseDot2SIMD(wRow, xRow)
					}
				})
			}
		})
	}
	wg.Wait()
	return nil
}

// Conv2DBackpropDjdw adds the gradient of the loss with respect to a
// convolution's weights into djdw.  See toolbox.Accelerator.
func (Accelerator) Conv2DBackpropDjdw(xt, djdyt, djdwt tensor.Tensor, p conv.Params) error {
	h, err := hosts([]string{"x", "djdy", "djdw"}, xt, djdyt, djdwt)
	if err != nil {
		return err
	}
	x, djdy, djdw := h[0], h[1], h[2]
	g, err := conv.NewGeometry("x", x.Shape, "djdw", djdw.Shape, p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdyt, g.OutputShape()...); err != nil {
		return err
	}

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

// Conv2DBackpropDjdx adds the gradient of the loss with respect to a
// convolution's input into djdx.  See toolbox.Accelerator.
func (Accelerator) Conv2DBackpropDjdx(djdyt, wt, djdxt tensor.Tensor, p conv.Params) error {
	h, err := hosts([]string{"djdy", "w", "djdx"}, djdyt, wt, djdxt)
	if err != nil {
		return err
	}
	djdy, w, djdx := h[0], h[1], h[2]
	g, err := conv.NewGeometry("djdx", djdx.Shape, "w", w.Shape, p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdyt, g.OutputShape()...); err != nil {
		return err
	}

	// Scatter each output gradient back onto the input pixels it was computed
	// from.  (The GPU instead gathers, to avoid write conflicts.)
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
