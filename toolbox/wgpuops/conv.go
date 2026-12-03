package wgpuops

import (
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
	"github.com/gogpu/wgpu"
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
// It runs two kernels in one submission: conv2dDjdwWGSL computes partial sums
// over splits of the output pixels, then colDot2WGSL adds them up.  The
// partial sums never leave the GPU.
func (acc *Accelerator) Conv2DBackpropDjdw(x, djdy, djdw *array.AF32, p conv.Params) error {
	g, err := conv.NewGeometry("x", x, "djdw", djdw, p)
	if err != nil {
		return err
	}
	if err := array.CheckShape("djdy", djdy, g.OutputShape()...); err != nil {
		return err
	}
	m := g.N * g.OH * g.OW
	n := len(djdw.V)
	if n == 0 {
		return nil
	}
	if m == 0 {
		clear(djdw.V)
		return nil
	}

	tilesX, tilesY := ceilDiv(g.K(), tileSize), ceilDiv(g.Cout, tileSize)
	splits, splitRows := djdwSplits(m, tilesX, tilesY, int(acc.limits.MaxComputeWorkgroupsPerDimension))
	convGrid, err := acc.tiledGrid("conv2d-djdw", tilesX*splits, tilesY)
	if err != nil {
		return err
	}
	reduceGrid, err := acc.tiledGrid("conv2d-djdw-reduce", min(ceilDiv(n, colDot2WorkgroupSize), colDot2MaxWorkgroups), 1)
	if err != nil {
		return err
	}
	for _, b := range []struct {
		name string
		n    int
	}{{"x", len(x.V)}, {"djdy", len(djdy.V)}, {"partial sums", splits * n}, {"djdw", n}} {
		if err := acc.checkBindingSize("conv2d-djdw "+b.name, b.n); err != nil {
			return err
		}
	}

	var bufs bufferList
	defer bufs.release()

	xBuf, err := bufs.upload(acc, "conv2d-djdw x", nonEmpty(x.V), 0)
	if err != nil {
		return err
	}
	djdyBuf, err := bufs.upload(acc, "conv2d-djdw djdy", nonEmpty(djdy.V), 0)
	if err != nil {
		return err
	}
	partialBuf, err := bufs.create(acc, "conv2d-djdw partial", uint64(splits*n)*4, wgpu.BufferUsageStorage)
	if err != nil {
		return err
	}
	outSize := uint64(n) * 4
	outBuf, err := bufs.create(acc, "conv2d-djdw output", outSize, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
	if err != nil {
		return err
	}
	staging, err := bufs.create(acc, "conv2d-djdw staging", outSize, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	if err != nil {
		return err
	}
	convParamsBuf, err := bufs.params(acc, convParams(g, splitRows)...)
	if err != nil {
		return err
	}
	reduceParamsBuf, err := bufs.params(acc, uint32(splits), uint32(n), 0 /* hasY */)
	if err != nil {
		return err
	}

	convBG, err := acc.conv2dDjdw.bindGroup(acc.device, xBuf, djdyBuf, partialBuf, convParamsBuf)
	if err != nil {
		return err
	}
	defer convBG.Release()
	reduceBG, err := acc.colDot2.bindGroup(acc.device, partialBuf, acc.placeholder, outBuf, reduceParamsBuf)
	if err != nil {
		return err
	}
	defer reduceBG.Release()

	err = acc.submit(func(enc *wgpu.CommandEncoder) error {
		if err := dispatch(enc, acc.conv2dDjdw, convBG, convGrid); err != nil {
			return err
		}
		if err := dispatch(enc, acc.colDot2, reduceBG, reduceGrid); err != nil {
			return err
		}
		enc.CopyBufferToBuffer(outBuf, 0, staging, 0, outSize)
		return nil
	})
	if err != nil {
		return err
	}
	return readback(staging, djdw.V)
}

const (
	// djdwTargetWorkgroups is roughly how many workgroups Conv2DBackpropDjdw
	// tries to launch, by splitting the sum over output pixels.  It only needs
	// to be enough to fill a large GPU several times over.
	djdwTargetWorkgroups = 1024

	// djdwMinSplitRows is the fewest output pixels each split sums over, so
	// that the work of loading tiles isn't swamped by the per-split overhead
	// and the partial sums buffer stays small.
	djdwMinSplitRows = 256
)

// djdwSplits chooses how to split the sum over m output pixels for the djdw
// kernel, given its tilesX x tilesY output tiles.  splitRows is a multiple of
// the tile size, and splits*splitRows covers m with every split nonempty.
func djdwSplits(m, tilesX, tilesY, maxWorkgroupsX int) (splits, splitRows int) {
	splits = ceilDiv(djdwTargetWorkgroups, tilesX*tilesY)
	splits = min(splits, ceilDiv(m, djdwMinSplitRows), maxWorkgroupsX/tilesX)
	splits = max(splits, 1)
	splitRows = ceilDiv(ceilDiv(m, splits), tileSize) * tileSize
	return ceilDiv(m, splitRows), splitRows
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
