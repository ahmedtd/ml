package simdops

import (
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// embeddingRow returns the table row for token ID id, or -1 if id isn't an
// integer in [0, vocabSize).
func embeddingRow(id float32, vocabSize int) int {
	// The comparisons are false for NaN.
	if !(id >= 0 && id < float32(vocabSize)) || id != float32(int(id)) {
		return -1
	}
	return int(id)
}

// Embedding looks up a row of w for each token ID.  See toolbox.Accelerator.
func (Accelerator) Embedding(w, ids, y tensor.Tensor) error {
	h, err := hosts([]string{"ids", "y"}, ids, y)
	if err != nil {
		return err
	}
	wt, err := live("w", w)
	if err != nil {
		return err
	}
	vocabSize, dim, n, err := tensor.EmbeddingShapes("w", w, ids, "y", y)
	if err != nil {
		return err
	}
	iv, yv := h[0].V, h[1].V
	for k := 0; k < n; k++ {
		out := yv[k*dim : k*dim+dim]
		if r := embeddingRow(iv[k], vocabSize); r >= 0 {
			// Only the looked-up rows of an F16 table are widened.
			if wt.h != nil {
				array.F16ToF32(out, wt.h[r*dim:r*dim+dim])
			} else {
				copy(out, wt.a.V[r*dim:r*dim+dim])
			}
		} else {
			clear(out)
		}
	}
	return nil
}

// EmbeddingBackpropDjdw adds each token's output gradient into its row of
// djdw.  See toolbox.Accelerator.
func (Accelerator) EmbeddingBackpropDjdw(ids, djdy, djdw tensor.Tensor) error {
	h, err := hosts([]string{"ids", "djdy", "djdw"}, ids, djdy, djdw)
	if err != nil {
		return err
	}
	vocabSize, dim, n, err := tensor.EmbeddingShapes("djdw", djdw, ids, "djdy", djdy)
	if err != nil {
		return err
	}
	iv, gv, out := h[0].V, h[1].V, h[2].V
	for k := 0; k < n; k++ {
		if r := embeddingRow(iv[k], vocabSize); r >= 0 {
			axpy(out[r*dim:r*dim+dim], 1, gv[k*dim:k*dim+dim])
		}
	}
	return nil
}
