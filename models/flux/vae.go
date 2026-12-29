package flux

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/conv"
)

// VAEConfig describes a Flux VAE (ComfyUI's
// comfy/ldm/modules/diffusionmodules/model.py Decoder and Encoder).
type VAEConfig struct {
	LatentChannels int
	Channels       int   // the decoder's base channel count
	ChannelMult    []int // per resolution level, from full resolution down
	ResBlocks      int   // per level of the encoder; the decoder has one more
	Groups         int   // GroupNorm groups

	// The latent format: the decoder's input is latent/Scale + Shift, for
	// a latent from the sampler (comfy/latent_formats.py, Flux.process_out).
	Scale, Shift float32
}

// FluxVAE is the Flux.1 VAE (ae.safetensors).
var FluxVAE = VAEConfig{
	LatentChannels: 16,
	Channels:       128,
	ChannelMult:    []int{1, 2, 4, 4},
	ResBlocks:      2,
	Groups:         32,
	Scale:          0.3611,
	Shift:          0.1159,
}

// Flux2VAE is the FLUX.2 VAE's decoder (diffusers' AutoencoderKLFlux2, as in
// black-forest-labs/FLUX.2-klein-4B), which MOSS-Image uses. Its checkpoint
// has a post_quant_conv. Its latents are normalized by batch norm statistics
// rather than Scale and Shift; see package mossimage.
var Flux2VAE = VAEConfig{
	LatentChannels: 32,
	Channels:       96,
	ChannelMult:    []int{1, 2, 4, 4},
	ResBlocks:      2,
	Groups:         32,
	Scale:          1,
}

// Downscale is the ratio of image pixels to latent pixels along each axis.
func (c VAEConfig) Downscale() int { return 1 << (len(c.ChannelMult) - 1) }

// Noise returns seeded Gaussian noise in the shape of the latent (C, H, W) of
// an image of the given size, whose sides are multiples of Downscale.
func (c VAEConfig) Noise(seed uint64, width, height int) *array.AF32 {
	down := c.Downscale()
	noise := array.MakeAF32(c.LatentChannels, height/down, width/down)
	r := rand.New(rand.NewPCG(seed, 0))
	for i := range noise.V {
		noise.V[i] = float32(r.NormFloat64())
	}
	return noise
}

const vaeNormEps = 1e-6

// VAE decodes Flux latents to images on an accelerator.
type VAE struct {
	Config VAEConfig

	// Trace, if set, is called during Decode with the activations (N, H, W,
	// C) after conv_in ("conv_in"), the mid block's parts ("mid.block_1",
	// "mid.attn_1", "mid"), each up level ("up.3" ... "up.0"), and the
	// decoder's output before mapping to [0, 1] ("decoded"). Once traced,
	// those activations stay allocated until Close.
	Trace func(name string, v *autograd.Value) error

	vaeNet
	graphs map[[2]int]*vaeGraph
}

// vaeNet is what a VAE's decoder and encoder have in common: their weights,
// and the layers they're made of.
type vaeNet struct {
	part    string // decoder or encoder
	groups  int    // GroupNorm groups
	acc     toolbox.Accelerator
	inf     *autograd.Inferrer
	weights map[string]*autograd.Value // by BFL's name, without the part
}

type vaeGraph struct {
	z, out *autograd.Value
	traced []tracePoint
}

type tracePoint struct {
	name string
	v    *autograd.Value
}

// LoadVAE reads a VAE's decoder weights (all of them F32, about 200 MB).
// path is a file with BFL's tensor names (ae.safetensors), or a directory of
// diffusers' AutoencoderKL (such as the vae directory of
// Tongyi-MAI/Z-Image-Turbo) or AutoencoderKLFlux2. A post_quant_conv, if the
// checkpoint has one, is applied before the decoder. Convolution weights are
// reordered from PyTorch's (out, in, kh, kw) to (out, kh, kw, in).
func LoadVAE(acc toolbox.Accelerator, path string, cfg VAEConfig) (*VAE, error) {
	net, err := loadVAENet(acc, path, "decoder", "post_quant_conv", cfg)
	if err != nil {
		return nil, err
	}
	return &VAE{Config: cfg, vaeNet: net, graphs: map[[2]int]*vaeGraph{}}, nil
}

// loadVAENet reads the weights of part of a VAE, and those of the convolution
// outside of it named extra, if there is one.
func loadVAENet(acc toolbox.Accelerator, path, part, extra string, cfg VAEConfig) (vaeNet, error) {
	f, err := array.MapCheckpoint(path)
	if err != nil {
		return vaeNet{}, err
	}
	defer f.Close()
	v := vaeNet{
		part:    part,
		groups:  cfg.Groups,
		acc:     acc,
		inf:     autograd.NewInferrer(acc),
		weights: map[string]*autograd.Value{},
	}
	for name := range f.Tensors {
		key, ok := strings.CutPrefix(name, part+".")
		if strings.HasPrefix(name, extra+".") {
			key = name
		} else if !ok {
			continue
		} else if key, ok = bflName(key, len(cfg.ChannelMult)); !ok {
			return vaeNet{}, fmt.Errorf("%s: unexpected tensor %s", path, name)
		}
		a, err := f.ReadAF32(name)
		if err != nil {
			return vaeNet{}, err
		}
		if len(a.Shape) == 4 {
			a = convWeight(a)
		}
		v.weights[key] = autograd.Concrete(a)
	}
	if _, ok := v.weights["conv_in.weight"]; !ok {
		return vaeNet{}, fmt.Errorf("%s: no %s weights", path, part)
	}
	return v, nil
}

// bflName returns the name in BFL's checkpoints of a tensor of a VAE's decoder
// or encoder, given its name in diffusers' AutoencoderKL, which has levels of
// resolution. BFL's names are returned as they are.
func bflName(name string, levels int) (string, bool) {
	parts := strings.Split(name, ".")
	at := func(i int) string {
		if i < len(parts) {
			return parts[i]
		}
		return ""
	}
	// The renames within a resnet or attention block.
	inner := strings.NewReplacer(
		"conv_shortcut.", "nin_shortcut.",
		"group_norm.", "norm.", "to_q.", "q.", "to_k.", "k.", "to_v.", "v.", "to_out.0.", "proj_out.")
	switch at(0) {
	case "conv_norm_out":
		return "norm_out." + strings.Join(parts[1:], "."), true
	case "mid_block":
		rest := strings.Join(parts[3:], ".")
		switch {
		case at(1) == "resnets" && (at(2) == "0" || at(2) == "1"):
			return fmt.Sprintf("mid.block_%d.%s", map[string]int{"0": 1, "1": 2}[at(2)], inner.Replace(rest)), true
		case at(1) == "attentions" && at(2) == "0":
			return "mid.attn_1." + inner.Replace(rest), true
		}
		return "", false
	case "up_blocks", "down_blocks":
		var k int
		if _, err := fmt.Sscan(at(1), &k); err != nil || k < 0 || k >= levels {
			return "", false
		}
		if at(0) == "down_blocks" {
			switch {
			case at(2) == "resnets":
				return fmt.Sprintf("down.%d.block.%s.%s", k, at(3), inner.Replace(strings.Join(parts[4:], "."))), true
			case at(2) == "downsamplers" && at(3) == "0":
				return fmt.Sprintf("down.%d.downsample.%s", k, strings.Join(parts[4:], ".")), true
			}
			return "", false
		}
		// Diffusers counts up from the lowest resolution, BFL down.
		level := levels - 1 - k
		switch {
		case at(2) == "resnets":
			return fmt.Sprintf("up.%d.block.%s.%s", level, at(3), inner.Replace(strings.Join(parts[4:], "."))), true
		case at(2) == "upsamplers" && at(3) == "0":
			return fmt.Sprintf("up.%d.upsample.%s", level, strings.Join(parts[4:], ".")), true
		}
		return "", false
	}
	return name, true
}

// convWeight reorders w (out, in, kh, kw) to (out, kh, kw, in).
func convWeight(w *array.AF32) *array.AF32 {
	o, in, kh, kw := w.Shape[0], w.Shape[1], w.Shape[2], w.Shape[3]
	out := array.MakeAF32(o, kh, kw, in)
	for a := range o {
		for b := range in {
			for y := range kh {
				for x := range kw {
					out.V[((a*kh+y)*kw+x)*in+b] = w.V[((a*in+b)*kh+y)*kw+x]
				}
			}
		}
	}
	return out
}

// Close frees the accelerator memory.
func (v *VAE) Close() {
	var roots []*autograd.Value
	for _, g := range v.graphs {
		roots = append(roots, g.out, g.z)
		for _, t := range g.traced {
			roots = append(roots, t.v)
		}
	}
	v.close(roots)
}

// close frees the weights, and the graphs that roots are the roots of.
func (v *vaeNet) close(roots []*autograd.Value) {
	for _, w := range v.weights {
		roots = append(roots, w)
	}
	autograd.Free(roots)
	v.inf.Close()
}

func (v *vaeNet) w(name string) *autograd.Value {
	w, ok := v.weights[name]
	if !ok {
		panic(fmt.Sprintf("flux: VAE checkpoint has no tensor %s.%s", v.part, name))
	}
	return w
}

func (v *vaeNet) conv(x *autograd.Value, name string) *autograd.Value {
	w := v.w(name + ".weight")
	return autograd.Conv2D(x, w, v.w(name+".bias"), conv.Same(w.Shape[1], w.Shape[2]))
}

func (v *vaeNet) norm(x *autograd.Value, name string) *autograd.Value {
	return autograd.GroupNorm(x, v.groups, v.w(name+".weight"), v.w(name+".bias"), vaeNormEps)
}

func (v *vaeNet) normSiLU(x *autograd.Value, name string) *autograd.Value {
	return autograd.Activate(act.SiLU, v.norm(x, name))
}

func (v *vaeNet) resBlock(x *autograd.Value, name string) *autograd.Value {
	h := v.conv(v.normSiLU(x, name+".norm1"), name+".conv1")
	h = v.conv(v.normSiLU(h, name+".norm2"), name+".conv2")
	if _, ok := v.weights[name+".nin_shortcut.weight"]; ok {
		x = v.conv(x, name+".nin_shortcut")
	}
	return autograd.Add(x, h)
}

// attnBlock is single-head self-attention over the pixels.
func (v *vaeNet) attnBlock(x *autograd.Value, name string) *autograd.Value {
	n, h, w, c := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	hn := autograd.Reshape(v.norm(x, name+".norm"), n, 1, h*w, c)
	// The 1x1 convolutions, as linears over the channels.
	proj := func(x *autograd.Value, p string) *autograd.Value {
		return autograd.Linear(x, autograd.Reshape(v.w(p+".weight"), c, c), v.w(p+".bias"))
	}
	a := autograd.FusedAttention(proj(hn, name+".q"), proj(hn, name+".k"), proj(hn, name+".v"),
		float32(1/math.Sqrt(float64(c))))
	return autograd.Add(x, autograd.Reshape(proj(a, name+".proj_out"), n, h, w, c))
}

func (v *VAE) graph(h, w int) *vaeGraph {
	if g, ok := v.graphs[[2]int{h, w}]; ok {
		return g
	}
	c := v.Config
	g := &vaeGraph{z: autograd.Concrete(array.MakeAF32(1, h, w, c.LatentChannels))}
	trace := func(name string, x *autograd.Value) {
		g.traced = append(g.traced, tracePoint{name, x})
	}
	x := g.z
	if _, ok := v.weights["post_quant_conv.weight"]; ok {
		x = v.conv(x, "post_quant_conv")
	}
	x = v.conv(x, "conv_in")
	trace("conv_in", x)
	x = v.resBlock(x, "mid.block_1")
	trace("mid.block_1", x)
	x = v.attnBlock(x, "mid.attn_1")
	trace("mid.attn_1", x)
	x = v.resBlock(x, "mid.block_2")
	trace("mid", x)
	for i := len(c.ChannelMult) - 1; i >= 0; i-- {
		for j := range c.ResBlocks + 1 {
			x = v.resBlock(x, fmt.Sprintf("up.%d.block.%d", i, j))
		}
		if i != 0 {
			x = v.conv(autograd.Upsample2x(x), fmt.Sprintf("up.%d.upsample.conv", i))
		}
		trace(fmt.Sprintf("up.%d", i), x)
	}
	g.out = v.conv(v.normSiLU(x, "norm_out"), "conv_out")
	v.graphs[[2]int{h, w}] = g
	return g
}

// Decode decodes a latent (C, h, w), in the sampler's space (as
// DiT.Forward's output, unpacked), to an image (8h, 8w, 3) with values in
// [0, 1].
func (v *VAE) Decode(latent *array.AF32) (*array.AF32, error) {
	c := v.Config
	if len(latent.Shape) != 3 || latent.Shape[0] != c.LatentChannels {
		return nil, fmt.Errorf("latent has shape %v, want (%d, h, w)", latent.Shape, c.LatentChannels)
	}
	h, w := latent.Shape[1], latent.Shape[2]
	g := v.graph(h, w)

	// (C, h, w) to (1, h, w, C), with the latent format undone.
	z := array.MakeAF32(1, h, w, c.LatentChannels)
	for ch := range c.LatentChannels {
		for p := range h * w {
			z.V[p*c.LatentChannels+ch] = latent.V[ch*h*w+p]/c.Scale + c.Shift
		}
	}
	if err := g.z.Set(v.acc, z); err != nil {
		return nil, err
	}
	roots := []*autograd.Value{g.out}
	if v.Trace != nil {
		for _, t := range g.traced {
			roots = append(roots, t.v)
		}
	}
	if err := v.inf.Infer(roots); err != nil {
		return nil, err
	}
	if v.Trace != nil {
		for _, t := range g.traced {
			if err := v.Trace(t.name, t.v); err != nil {
				return nil, err
			}
		}
		if err := v.Trace("decoded", g.out); err != nil {
			return nil, err
		}
	}
	img := array.MakeAF32(g.out.Shape...)
	if err := g.out.Get(img); err != nil {
		return nil, err
	}
	img.Shape = img.Shape[1:]
	for i, x := range img.V {
		img.V[i] = min(max((x+1)/2, 0), 1)
	}
	return img, nil
}
