package simdops

// Operations for transformer models: broadcast multiplies, activations,
// batched matrix products, axis permutations, softmax, and normalization.
// See toolbox.Accelerator for their definitions.

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/chewxy/math32"
)

// checkDistinct returns an error if out is the same tensor as any of ins.
// The CPU implementations would silently compute garbage if an output
// aliased an input, so enforce the interface's rule.
func checkDistinct(outName string, out *array.AF32, ins ...*array.AF32) error {
	for _, in := range ins {
		if in == out {
			return fmt.Errorf("output %s must not also be an input", outName)
		}
	}
	return nil
}

func (Accelerator) Mul(a, b, y tensor.Tensor) error {
	h, err := hosts([]string{"a", "b", "y"}, a, b, y)
	if err != nil {
		return err
	}
	if err := checkBroadcast(a, b, y); err != nil {
		return err
	}
	av, bv, yv := h[0].V, h[1].V, h[2].V
	forBroadcastRows(len(av), len(bv), func(off int) {
		ar, yr := av[off:off+len(bv)], yv[off:off+len(bv)]
		for i, v := range bv {
			yr[i] = ar[i] * v
		}
	})
	return nil
}

func (Accelerator) MulAddInto(a, b, dst tensor.Tensor) error {
	h, err := hosts([]string{"a", "b", "dst"}, a, b, dst)
	if err != nil {
		return err
	}
	if err := tensor.CheckSuffix("b", b, "a", a.Shape()); err != nil {
		return err
	}
	if err := tensor.CheckShape("dst", dst, a.Shape()...); err != nil {
		return err
	}
	if err := checkDistinct("dst", h[2], h[0], h[1]); err != nil {
		return err
	}
	av, bv, dv := h[0].V, h[1].V, h[2].V
	forBroadcastRows(len(av), len(bv), func(off int) {
		ar, dr := av[off:off+len(bv)], dv[off:off+len(bv)]
		for i, v := range bv {
			dr[i] += ar[i] * v
		}
	})
	return nil
}

func (Accelerator) MulSumInto(a, b, dst tensor.Tensor) error {
	h, err := hosts([]string{"a", "b", "dst"}, a, b, dst)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, a.Shape()...); err != nil {
		return err
	}
	if err := tensor.CheckSuffix("dst", dst, "a", a.Shape()); err != nil {
		return err
	}
	if err := checkDistinct("dst", h[2], h[0], h[1]); err != nil {
		return err
	}
	av, bv, dv := h[0].V, h[1].V, h[2].V
	forBroadcastRows(len(av), len(dv), func(off int) {
		ar, br := av[off:off+len(dv)], bv[off:off+len(dv)]
		for i := range dv {
			dv[i] += ar[i] * br[i]
		}
	})
	return nil
}

func (Accelerator) Activation(f act.Activation, x, y tensor.Tensor) error {
	if err := f.Check(); err != nil {
		return err
	}
	h, err := hosts([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	if err := checkSameShapes([]string{"x", "y"}, x, y); err != nil {
		return err
	}
	xv, yv := h[0].V, h[1].V
	for i, v := range xv {
		yv[i] = float32(f.F(float64(v)))
	}
	return nil
}

func (Accelerator) ActivationBackprop(f act.Activation, x, djdy, djdx tensor.Tensor) error {
	if err := f.Check(); err != nil {
		return err
	}
	h, err := hosts([]string{"x", "djdy", "djdx"}, x, djdy, djdx)
	if err != nil {
		return err
	}
	if err := checkSameShapes([]string{"x", "djdy", "djdx"}, x, djdy, djdx); err != nil {
		return err
	}
	if err := checkDistinct("djdx", h[2], h[0], h[1]); err != nil {
		return err
	}
	xv, gv, dv := h[0].V, h[1].V, h[2].V
	for i, v := range xv {
		dv[i] += gv[i] * float32(f.DF(float64(v)))
	}
	return nil
}

func (Accelerator) MatMul(a, b, y tensor.Tensor, p matmul.Params) error {
	h, err := hosts([]string{"a", "b", "y"}, a, b, y)
	if err != nil {
		return err
	}
	g, err := matmul.NewGeometry("a", a.Shape(), "b", b.Shape(), "y", y.Shape(), p)
	if err != nil {
		return err
	}
	if err := checkDistinct("y", h[2], h[0], h[1]); err != nil {
		return err
	}
	av, bv, yv := h[0].V, h[1].V, h[2].V
	M, K, N := g.M, g.K, g.N
	scale := p.EffectiveScale()

	// Each y[i, j] is a dot product over k, so lay out A as (M, K) and B as
	// (N, K), transposing whichever is stored the other way.
	var aT, bT []float32
	if p.TransA {
		buf := getScratch(M * K)
		defer putScratch(buf)
		aT = *buf
	}
	if !p.TransB {
		buf := getScratch(N * K)
		defer putScratch(buf)
		bT = *buf
	}

	for bi := 0; bi < g.Batch; bi++ {
		aMat := av[bi*M*K : (bi+1)*M*K]
		if p.TransA {
			transposeMul(aT, aMat, nil, K, M)
			aMat = aT
		}
		bMat := bv[bi*K*N : (bi+1)*K*N]
		if !p.TransB {
			transposeMul(bT, bMat, nil, K, N)
			bMat = bT
		}
		yMat := yv[bi*M*N : (bi+1)*M*N]
		for i := 0; i < M; i++ {
			aRow := aMat[i*K : i*K+K]
			yRow := yMat[i*N : i*N+N]
			for j := range yRow {
				v := scale * denseDot2SIMD(aRow, bMat[j*K:j*K+K])
				if p.Accumulate {
					yRow[j] += v
				} else {
					yRow[j] = v
				}
			}
		}
	}
	return nil
}

func (Accelerator) Permute(x, y tensor.Tensor, perm []int, accumulate bool) error {
	h, err := hosts([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	outShape, err := tensor.PermuteShape(x.Shape(), perm)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("y", y, outShape...); err != nil {
		return err
	}
	if err := checkDistinct("y", h[1], h[0]); err != nil {
		return err
	}
	xv, yv := h[0].V, h[1].V
	if len(yv) == 0 {
		return nil
	}

	// Walk y in order, keeping the matching offset into x up to date.
	// stride[d] is the step in x for a step along axis d of y.
	r := len(perm)
	xStrides := tensor.Strides(x.Shape())
	stride := make([]int, r)
	for d, p := range perm {
		stride[d] = xStrides[p]
	}
	idx := make([]int, r)
	xOff := 0
	for i := range yv {
		if accumulate {
			yv[i] += xv[xOff]
		} else {
			yv[i] = xv[xOff]
		}
		// Increment the multi-index, last axis fastest.
		for d := r - 1; d >= 0; d-- {
			idx[d]++
			xOff += stride[d]
			if idx[d] < outShape[d] {
				break
			}
			xOff -= idx[d] * stride[d]
			idx[d] = 0
		}
	}
	return nil
}

// lastAxisRows validates that the tensors have the same shape, of rank at
// least 1, and returns it as (rows, n), with n the length of the last axis.
func lastAxisRows(names []string, ts ...tensor.Tensor) (rows, n int, err error) {
	if err := checkSameShapes(names, ts...); err != nil {
		return 0, 0, err
	}
	s := ts[0].Shape()
	if len(s) == 0 {
		return 0, 0, fmt.Errorf("%s must have rank at least 1", names[0])
	}
	n = s[len(s)-1]
	if n == 0 {
		return 0, 0, nil
	}
	return tensor.Size(s) / n, n, nil
}

func (Accelerator) Softmax(x, y tensor.Tensor) error {
	h, err := hosts([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	rows, n, err := lastAxisRows([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	xv, yv := h[0].V, h[1].V
	for r := 0; r < rows; r++ {
		xr, yr := xv[r*n:r*n+n], yv[r*n:r*n+n]
		// For stability, use softmax(v) = softmax(v - max(v)).
		m := xr[0]
		for _, v := range xr[1:] {
			m = max(m, v)
		}
		var sum float64
		for i, v := range xr {
			e := math32.Exp(v - m)
			yr[i] = e
			sum += float64(e)
		}
		inv := float32(1 / sum)
		for i := range yr {
			yr[i] *= inv
		}
	}
	return nil
}

// Attention runs one query at a time, so only one query's scores exist at
// once.
func (Accelerator) Attention(q, k, v, y tensor.Tensor, scale float32) error {
	h, err := hosts([]string{"q", "k", "v", "y"}, q, k, v, y)
	if err != nil {
		return err
	}
	g, err := matmul.NewAttentionGeometry(q.Shape(), k.Shape(), v.Shape(), y.Shape())
	if err != nil {
		return err
	}
	if err := checkDistinct("y", h[3], h[0], h[1], h[2]); err != nil {
		return err
	}
	qv, kv, vv, yv := h[0].V, h[1].V, h[2].V, h[3].V
	D := g.D
	scores := make([]float32, g.Tk)
	for b := range g.Batch {
		kb, vb := kv[b*g.Tk*D:(b+1)*g.Tk*D], vv[b*g.Tk*D:(b+1)*g.Tk*D]
		for i := range g.Tq {
			row := (b*g.Tq + i) * D
			qr, yr := qv[row:row+D], yv[row:row+D]
			m := float32(math.Inf(-1))
			for j := range scores {
				scores[j] = scale * denseDot2SIMD(qr, kb[j*D:j*D+D])
				m = max(m, scores[j])
			}
			var sum float64
			for j, s := range scores {
				scores[j] = math32.Exp(s - m)
				sum += float64(scores[j])
			}
			clear(yr)
			for j, s := range scores {
				w := s * float32(1/sum)
				for d, x := range vb[j*D : j*D+D] {
					yr[d] += w * x
				}
			}
		}
	}
	return nil
}

func (Accelerator) SoftmaxBackprop(y, djdy, djdx tensor.Tensor) error {
	h, err := hosts([]string{"y", "djdy", "djdx"}, y, djdy, djdx)
	if err != nil {
		return err
	}
	rows, n, err := lastAxisRows([]string{"y", "djdy", "djdx"}, y, djdy, djdx)
	if err != nil {
		return err
	}
	if err := checkDistinct("djdx", h[2], h[0], h[1]); err != nil {
		return err
	}
	yv, gv, dv := h[0].V, h[1].V, h[2].V
	for r := 0; r < rows; r++ {
		yr, gr, dr := yv[r*n:r*n+n], gv[r*n:r*n+n], dv[r*n:r*n+n]
		dot := denseDot2SIMD(yr, gr)
		for i := range dr {
			dr[i] += yr[i] * (gr[i] - dot)
		}
	}
	return nil
}

// normStats returns the mean (0 unless center) and reciprocal standard
// deviation of row for Normalize.
func normStats(row []float32, eps float32, center bool) (mean, rstd float64) {
	n := float64(len(row))
	if center {
		var sum float64
		for _, v := range row {
			sum += float64(v)
		}
		mean = sum / n
	}
	var sq float64
	for _, v := range row {
		d := float64(v) - mean
		sq += d * d
	}
	return mean, 1 / math.Sqrt(sq/n+float64(eps))
}

func (Accelerator) Normalize(x, y tensor.Tensor, eps float32, center bool) error {
	h, err := hosts([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	rows, n, err := lastAxisRows([]string{"x", "y"}, x, y)
	if err != nil {
		return err
	}
	xv, yv := h[0].V, h[1].V
	for r := 0; r < rows; r++ {
		xr, yr := xv[r*n:r*n+n], yv[r*n:r*n+n]
		mean, rstd := normStats(xr, eps, center)
		for i, v := range xr {
			yr[i] = float32((float64(v) - mean) * rstd)
		}
	}
	return nil
}

func (Accelerator) NormalizeBackprop(x, djdy, djdx tensor.Tensor, eps float32, center bool) error {
	h, err := hosts([]string{"x", "djdy", "djdx"}, x, djdy, djdx)
	if err != nil {
		return err
	}
	rows, n, err := lastAxisRows([]string{"x", "djdy", "djdx"}, x, djdy, djdx)
	if err != nil {
		return err
	}
	if err := checkDistinct("djdx", h[2], h[0], h[1]); err != nil {
		return err
	}
	xv, gv, dv := h[0].V, h[1].V, h[2].V
	for r := 0; r < rows; r++ {
		xr, gr, dr := xv[r*n:r*n+n], gv[r*n:r*n+n], dv[r*n:r*n+n]
		mean, rstd := normStats(xr, eps, center)
		var sumG, sumGX float64
		for i, v := range xr {
			g := float64(gr[i])
			sumG += g
			sumGX += g * (float64(v) - mean) * rstd
		}
		meanG, meanGX := sumG/float64(n), sumGX/float64(n)
		if !center {
			meanG = 0
		}
		for i, v := range xr {
			xhat := (float64(v) - mean) * rstd
			dr[i] += float32(rstd * (float64(gr[i]) - meanG - xhat*meanGX))
		}
	}
	return nil
}
