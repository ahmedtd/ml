package wgpuops

import (
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// ropeWGSL rotates one pair of features per element i: pair j = i % half of
// row i / half, whose position is (i / half / H) % T.
var ropeWGSL = elementwiseWGSL(
	[]string{"read> x: array<f32>", "read> cosT: array<f32>", "read> sinT: array<f32>", "read_write> y: array<f32>"},
	"    half: u32,\n    heads: u32,\n    T: u32,\n    inverse: u32,\n    accumulate: u32,\n    _pad0: u32,\n    _pad1: u32,\n",
	`        let j = i % params.half;
        let t = (i / params.half / params.heads) % params.T;
        let c = cosT[t * params.half + j];
        var s = sinT[t * params.half + j];
        if (params.inverse != 0u) {
            s = -s;
        }
        let x0 = x[2u * i];
        let x1 = x[2u * i + 1u];
        let y0 = c * x0 - s * x1;
        let y1 = s * x0 + c * x1;
        if (params.accumulate != 0u) {
            y[2u * i] = y[2u * i] + y0;
            y[2u * i + 1u] = y[2u * i + 1u] + y1;
        } else {
            y[2u * i] = y0;
            y[2u * i + 1u] = y1;
        }`)

// Rope applies rotary position embeddings.  See toolbox.Accelerator.
func (acc *Accelerator) Rope(x, cos, sin, y tensor.Tensor, inverse, accumulate bool) error {
	bufs, err := acc.buffers([]string{"x", "cos", "sin", "y"}, x, cos, sin, y)
	if err != nil {
		return err
	}
	T, H, half, err := tensor.RopeShapes(x, cos, sin, y)
	if err != nil {
		return err
	}
	n := tensor.Size(x.Shape()) / 2
	if n == 0 {
		return nil
	}
	params := []uint32{uint32(n), uint32(half), uint32(H), uint32(T), 0, 0}
	if inverse {
		params[4] = 1
	}
	if accumulate {
		params[5] = 1
	}
	return acc.run(acc.rope, elementwiseGrid(n), bufs, params, false)
}
