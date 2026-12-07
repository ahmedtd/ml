package simdops

import (
	"github.com/ahmedtd/ml/toolbox/tensor"
)

func (Accelerator) Rope(x, cos, sin, y tensor.Tensor, inverse, accumulate bool) error {
	h, err := hosts([]string{"x", "cos", "sin", "y"}, x, cos, sin, y)
	if err != nil {
		return err
	}
	if err := checkDistinct("y", h[3], h[0], h[1], h[2]); err != nil {
		return err
	}
	T, H, half, err := tensor.RopeShapes(x, cos, sin, y)
	if err != nil {
		return err
	}
	xv, cv, sv, yv := h[0].V, h[1].V, h[2].V, h[3].V
	sign := float32(1)
	if inverse {
		sign = -1
	}
	rows := len(xv) / (2 * half) // one row per (batch, t, h)
	for r := range rows {
		t := r / H % T
		cr, sr := cv[t*half:][:half], sv[t*half:][:half]
		xr, yr := xv[r*2*half:][:2*half], yv[r*2*half:][:2*half]
		for j := range half {
			c, s := cr[j], sign*sr[j]
			x0, x1 := xr[2*j], xr[2*j+1]
			y0, y1 := c*x0-s*x1, s*x0+c*x1
			if accumulate {
				yr[2*j] += y0
				yr[2*j+1] += y1
			} else {
				yr[2*j], yr[2*j+1] = y0, y1
			}
		}
	}
	return nil
}
