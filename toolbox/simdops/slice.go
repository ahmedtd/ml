package simdops

import (
	"github.com/ahmedtd/ml/toolbox/tensor"
)

func (Accelerator) Slice(x, y tensor.Tensor, axis, start int, accumulate bool) error {
	return sliceCopy(x, y, axis, start, accumulate, false)
}

func (Accelerator) SliceInto(x, y tensor.Tensor, axis, start int, accumulate bool) error {
	return sliceCopy(x, y, axis, start, accumulate, true)
}

// sliceCopy copies between the block of the big tensor that starts at start
// along axis and the whole small tensor: from x (big) to y (small) for
// Slice, from x (small) into y (big) for SliceInto.
func sliceCopy(x, y tensor.Tensor, axis, start int, accumulate, into bool) error {
	h, err := hosts([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	if err := checkDistinct("y", h[1], h[0]); err != nil {
		return err
	}
	big, small, bigT, smallT, bigName, smallName := h[0], h[1], x, y, "x", "y"
	if into {
		big, small, bigT, smallT, bigName, smallName = h[1], h[0], y, x, "y", "x"
	}
	outer, bigLen, smallLen, inner, err := tensor.SliceShapes(bigName, bigT, smallName, smallT, axis, start)
	if err != nil {
		return err
	}
	// Each outer index's block is contiguous in both tensors.
	n := smallLen * inner
	for o := range outer {
		b := big.V[(o*bigLen+start)*inner:][:n]
		s := small.V[o*n:][:n]
		src, dst := b, s
		if into {
			src, dst = s, b
		}
		if accumulate {
			for i, v := range src {
				dst[i] += v
			}
		} else {
			copy(dst, src)
		}
	}
	return nil
}
