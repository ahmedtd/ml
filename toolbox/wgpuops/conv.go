package wgpuops

import (
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
)

// Conv2D computes a 2D convolution plus bias.  See toolbox.Accelerator and
// conv2dWGSL.
func (acc *Accelerator) Conv2D(w, x, b, y *array.AF32, p conv.Params) error {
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

	m := g.N * g.OH * g.OW
	return acc.runKernel("conv2d", acc.conv2d,
		ceilDiv(g.Cout, tileSize), ceilDiv(m, tileSize),
		[][]float32{x.V, w.V, b.V}, y.V,
		convParams(g, 0)...)
}

// Conv2DBackpropDjdw computes the gradient of the loss with respect to a
// convolution's weights.  See toolbox.Accelerator and conv2dDjdwWGSL.
//
// It is a split sum (see split.go): conv2dDjdwWGSL computes partial sums
// over splits of the output pixels, then colDot2WGSL adds them up.
func (acc *Accelerator) Conv2DBackpropDjdw(x, djdy, djdw *array.AF32, p conv.Params) error {
	g, err := conv.NewGeometry("x", x, "djdw", djdw, p)
	if err != nil {
		return err
	}
	if err := array.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}

	m := g.N * g.OH * g.OW
	tilesX, tilesY := ceilDiv(g.K(), tileSize), ceilDiv(g.Cout, tileSize)
	maxWG := int(acc.limits.MaxComputeWorkgroupsPerDimension)
	splits, splitRows := sumSplits(m, tilesX*tilesY, maxWG/tilesX)
	wg, err := acc.tiledGrid("conv2d-djdw", tilesX*splits, tilesY)
	if err != nil {
		return err
	}
	return acc.runSplitSum("conv2d-djdw", acc.conv2dDjdw, wg,
		[][]float32{x.V, djdy.V}, splits, djdw.V,
		convParams(g, splitRows)...)
}

// Conv2DBackpropDjdx computes the gradient of the loss with respect to a
// convolution's input.  See toolbox.Accelerator and conv2dDjdxWGSL.
func (acc *Accelerator) Conv2DBackpropDjdx(djdy, w, djdx *array.AF32, p conv.Params) error {
	g, err := conv.NewGeometry("djdx", djdx, "w", w, p)
	if err != nil {
		return err
	}
	if err := array.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}

	pixels := g.N * g.H * g.W
	return acc.runKernel("conv2d-djdx", acc.conv2dDjdx,
		ceilDiv(g.Cin, tileSize), ceilDiv(pixels, tileSize),
		[][]float32{djdy.V, w.V}, djdx.V,
		convParams(g, 0)...)
}

// convParams packs g and splitRows (used only by conv2dDjdwWGSL) in the order
// of convParamsWGSL's Params struct.  The derived sizes (M, K, P, R) fit in
// u32 because each is the element count of a tensor (or a factor of one)
// that has been checked to fit in a binding.
func convParams(g conv.Geometry, splitRows int) []uint32 {
	return []uint32{
		uint32(g.N), uint32(g.H), uint32(g.W), uint32(g.Cin),
		uint32(g.OH), uint32(g.OW), uint32(g.KH), uint32(g.KW),
		uint32(g.Cout), uint32(g.StrideH), uint32(g.StrideW), uint32(g.PadH),
		uint32(g.PadW), uint32(g.N * g.OH * g.OW), uint32(g.K()), uint32(g.N * g.H * g.W),
		uint32(g.KH * g.KW * g.Cout), uint32(splitRows), 0, 0,
	}
}
