package wgpuops

import (
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Conv2D computes a 2D convolution plus bias.  See toolbox.Accelerator and
// conv2dWGSL.
func (acc *Accelerator) Conv2D(w, x, b, y tensor.Tensor, p conv.Params) error {
	bufs, err := acc.buffers([]string{"x", "w", "b", "y"}, x, w, b, y)
	if err != nil {
		return err
	}
	g, err := conv.NewGeometry("x", x.Shape(), "w", w.Shape(), p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("b", b, g.Cout); err != nil {
		return err
	}
	if err := tensor.CheckShape("y", y, g.OutputShape()...); err != nil {
		return err
	}

	m := g.N * g.OH * g.OW
	return acc.runTiled(acc.conv2d, m*g.Cout,
		ceilDiv(g.Cout, tileSize), ceilDiv(m, tileSize), bufs,
		convParams(g, 0)...)
}

// Conv2DBackpropDjdw adds the gradient of the loss with respect to a
// convolution's weights into djdw.  See toolbox.Accelerator and
// conv2dDjdwWGSL.
//
// It is a split sum (see split.go): conv2dDjdwWGSL computes partial sums
// over splits of the output pixels, then colSumAccumulateWGSL adds them up.
func (acc *Accelerator) Conv2DBackpropDjdw(x, djdy, djdw tensor.Tensor, p conv.Params) error {
	bufs, err := acc.buffers([]string{"x", "djdy", "djdw"}, x, djdy, djdw)
	if err != nil {
		return err
	}
	g, err := conv.NewGeometry("x", x.Shape(), "djdw", djdw.Shape(), p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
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
	return acc.runSplitSum(acc.conv2dDjdw, wg, bufs[:2], splits, bufs[2],
		convParams(g, splitRows)...)
}

// Conv2DBackpropDjdx adds the gradient of the loss with respect to a
// convolution's input into djdx.  See toolbox.Accelerator and conv2dDjdxWGSL.
func (acc *Accelerator) Conv2DBackpropDjdx(djdy, w, djdx tensor.Tensor, p conv.Params) error {
	bufs, err := acc.buffers([]string{"djdy", "w", "djdx"}, djdy, w, djdx)
	if err != nil {
		return err
	}
	g, err := conv.NewGeometry("djdx", djdx.Shape(), "w", w.Shape(), p)
	if err != nil {
		return err
	}
	if err := tensor.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}

	pixels := g.N * g.H * g.W
	return acc.runTiled(acc.conv2dDjdx, pixels*g.Cin,
		ceilDiv(g.Cin, tileSize), ceilDiv(pixels, tileSize), bufs,
		convParams(g, 0)...)
}

// convParams packs g and splitRows (used only by conv2dDjdwWGSL) in the order
// of convParamsWGSL's Params struct.  The derived sizes (M, K, P, R) fit in
// u32 because each is the element count of a tensor (or a factor of one),
// all of which are checked to fit in a binding when allocated.
func convParams(g conv.Geometry, splitRows int) []uint32 {
	return []uint32{
		uint32(g.N), uint32(g.H), uint32(g.W), uint32(g.Cin),
		uint32(g.OH), uint32(g.OW), uint32(g.KH), uint32(g.KW),
		uint32(g.Cout), uint32(g.StrideH), uint32(g.StrideW), uint32(g.PadH),
		uint32(g.PadW), uint32(g.N * g.OH * g.OW), uint32(g.K()), uint32(g.N * g.H * g.W),
		uint32(g.KH * g.KW * g.Cout), uint32(splitRows), 0, 0,
	}
}
