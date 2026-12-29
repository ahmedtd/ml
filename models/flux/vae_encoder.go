package flux

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/conv"
)

// VAEEncoder encodes images to Flux latents on an accelerator: it's the other
// half of a VAE, for training and for starting from an image.
type VAEEncoder struct {
	Config VAEConfig

	vaeNet
	graphs map[[2]int]*vaeEncoderGraph
}

type vaeEncoderGraph struct {
	img, mean *autograd.Value
}

// LoadVAEEncoder reads a VAE's encoder weights, from the same files as
// LoadVAE. A quant_conv, if the checkpoint has one, is applied after the
// encoder. cfg.Channels isn't used: FLUX.2's encoder is wider than its
// decoder, and the weights say how wide.
func LoadVAEEncoder(acc toolbox.Accelerator, path string, cfg VAEConfig) (*VAEEncoder, error) {
	net, err := loadVAENet(acc, path, "encoder", "quant_conv", cfg)
	if err != nil {
		return nil, err
	}
	return &VAEEncoder{Config: cfg, vaeNet: net, graphs: map[[2]int]*vaeEncoderGraph{}}, nil
}

// Close frees the accelerator memory.
func (v *VAEEncoder) Close() {
	var roots []*autograd.Value
	for _, g := range v.graphs {
		roots = append(roots, g.img, g.mean)
	}
	v.close(roots)
}

// downsample halves the height and width of x. The convolution is padded
// only at the bottom and right.
func (v *VAEEncoder) downsample(x *autograd.Value, name string) *autograd.Value {
	n, h, w, c := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	x = autograd.Concat(1, x, autograd.Zeros(n, 1, w, c))
	x = autograd.Concat(2, x, autograd.Zeros(n, h+1, 1, c))
	return autograd.Conv2D(x, v.w(name+".weight"), v.w(name+".bias"), conv.Params{StrideH: 2, StrideW: 2})
}

// graph returns the graph for an h x w image, building it the first time.
func (v *VAEEncoder) graph(h, w int) *vaeEncoderGraph {
	if g, ok := v.graphs[[2]int{h, w}]; ok {
		return g
	}
	c := v.Config
	g := &vaeEncoderGraph{img: autograd.Concrete(array.MakeAF32(1, h, w, 3))}
	x := v.conv(g.img, "conv_in")
	for i := range c.ChannelMult {
		for j := range c.ResBlocks {
			x = v.resBlock(x, fmt.Sprintf("down.%d.block.%d", i, j))
		}
		if i != len(c.ChannelMult)-1 {
			x = v.downsample(x, fmt.Sprintf("down.%d.downsample.conv", i))
		}
	}
	x = v.resBlock(x, "mid.block_1")
	x = v.attnBlock(x, "mid.attn_1")
	x = v.resBlock(x, "mid.block_2")
	x = v.conv(v.normSiLU(x, "norm_out"), "conv_out")
	if _, ok := v.weights["quant_conv.weight"]; ok {
		x = v.conv(x, "quant_conv")
	}
	// The other half of the channels are the log variance.
	g.mean = autograd.Slice(x, 3, 0, c.LatentChannels)
	v.graphs[[2]int{h, w}] = g
	return g
}

// Encode encodes an image (H, W, 3) with values in [0, 1], as Decode returns,
// to a latent (C, H/8, W/8) in the sampler's space, as Decode takes. H and W
// must be multiples of Config.Downscale(). The latent is the mean of the
// encoder's distribution, rather than a sample from it.
func (v *VAEEncoder) Encode(img *array.AF32) (*array.AF32, error) {
	c := v.Config
	down := c.Downscale()
	if len(img.Shape) != 3 || img.Shape[2] != 3 || len(img.V) == 0 || img.Shape[0]%down != 0 || img.Shape[1]%down != 0 {
		return nil, fmt.Errorf("image has shape %v, want (H, W, 3) with H and W multiples of %d", img.Shape, down)
	}
	h, w := img.Shape[0], img.Shape[1]
	g := v.graph(h, w)
	in := array.MakeAF32(1, h, w, 3)
	for i, x := range img.V {
		in.V[i] = 2*x - 1
	}
	if err := g.img.Set(v.acc, in); err != nil {
		return nil, err
	}
	if err := v.inf.Infer([]*autograd.Value{g.mean}); err != nil {
		return nil, err
	}
	mean := array.MakeAF32(g.mean.Shape...)
	if err := g.mean.Get(mean); err != nil {
		return nil, err
	}
	// (1, h, w, C) to (C, h, w), in the latent format.
	h, w = h/down, w/down
	latent := array.MakeAF32(c.LatentChannels, h, w)
	for ch := range c.LatentChannels {
		for p := range h * w {
			latent.V[ch*h*w+p] = (mean.V[p*c.LatentChannels+ch] - c.Shift) * c.Scale
		}
	}
	return latent, nil
}
