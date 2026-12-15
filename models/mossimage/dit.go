// Package mossimage runs MOSS-Image (OpenMOSS-Team/MOSS-Image-Base and
// MOSS-Image-SFT), a text-to-image model: its prompt encoding (with Qwen3.5's
// text model, from package qwen35), its transformer, its sampler, and its
// decoding with FLUX.2's VAE. It follows the release's own
// pipeline_moss_image.py.
package mossimage

import (
	"fmt"
	"math"
	"slices"

	"github.com/ahmedtd/ml/models/internal/stream"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// DiTConfig describes a MOSS-Image transformer.
type DiTConfig struct {
	Dim     int // width of the tokens
	FFN     int // hidden width of the feed-forward layers
	Heads   int
	Layers  int // blocks over the image and text together
	TextDim int // width of the text encoder's output
	// FreqDim is the width of the timestep's sinusoidal embedding.
	FreqDim int
	// LatentChannels is the number of channels of the latent, each pixel of
	// which is a token.
	LatentChannels int
	// RopeBase is the base of the RoPE frequencies, which are on four
	// axes, each with a quarter of each head's features.
	RopeBase float64
}

// Base is MOSS-Image-Base's configuration, and MOSS-Image-SFT's.
var Base = DiTConfig{
	Dim:            3072,
	FFN:            8192,
	Heads:          24,
	Layers:         42,
	TextDim:        4096,
	FreqDim:        256,
	LatentChannels: 128,
	RopeBase:       10000,
}

func (c DiTConfig) headDim() int { return c.Dim / c.Heads }

// textBlocks is the number of blocks that refine the text alone.
const textBlocks = 2

// normEps is the epsilon of all the RMSNorms.
const normEps = 1e-6

// DiT is a MOSS-Image transformer. Its blocks' weights are streamed from a
// memory-mapped checkpoint, or kept on the accelerator if they fit; see
// stream.Weights. The other weights stay on the accelerator.
type DiT struct {
	Config DiTConfig

	// Trace, if set, is called with intermediate activations during
	// Forward: "text" (the refined text tokens) and "layers.N" (the image
	// and text tokens together, after block N). It's for tests. The
	// values may be overwritten after Trace returns.
	Trace func(name string, v *autograd.Value) error

	acc     toolbox.Accelerator
	weights *stream.Weights
	inf     *autograd.Inferrer

	resident map[string]*autograd.Value // all but the blocks' weights
	block    map[string]*autograd.Value // one block's, by suffix

	ones   *autograd.Value // (Dim) ones, for modulation's 1 + scale
	graphs map[[3]int]*ditGraphs
}

// LoadDiT maps the checkpoint at path and prepares the model on acc. The file
// stays mapped until Close. Its weights may be BF16, F16 or (unscaled)
// F8_E4M3. path is the transformer directory of the release, or a file with
// its tensor names.
func LoadDiT(acc toolbox.Accelerator, path string, cfg DiTConfig) (*DiT, error) {
	weights, err := stream.Open(acc, path)
	if err != nil {
		return nil, err
	}
	d := &DiT{
		Config:   cfg,
		acc:      acc,
		weights:  weights,
		inf:      autograd.NewInferrer(acc),
		resident: map[string]*autograd.Value{},
		block:    map[string]*autograd.Value{},
		graphs:   map[[3]int]*ditGraphs{},
	}
	if err := d.init(); err != nil {
		d.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return d, nil
}

// prefixes are what may be put before the tensors' names: nothing, or
// ComfyUI's, or (in the tests' tiny model) "weights.".
var prefixes = []string{"", "model.diffusion_model.", "weights."}

func (d *DiT) init() error {
	c := d.Config
	if !d.weights.FindPrefix("shared_block_modulation.weight", prefixes...) {
		return fmt.Errorf("not a MOSS-Image transformer: no tensor shared_block_modulation.weight")
	}
	if err := d.weights.CheckFormats(); err != nil {
		return err
	}
	if err := d.weights.CheckBlocks("layers", c.Layers); err != nil {
		return err
	}
	if err := d.weights.CheckBlocks("text_embedder.blocks", textBlocks); err != nil {
		return err
	}
	dh := c.headDim()
	for name, shape := range map[string][]int{
		"video_embedder.weight":                {c.Dim, c.LatentChannels},
		"text_embedder.proj.weight":            {c.Dim, c.TextDim},
		"time_embedding.0.weight":              {c.Dim, c.FreqDim},
		"time_embedding.2.weight":              {c.Dim, c.Dim},
		"shared_block_modulation.weight":       {6 * c.Dim, c.Dim},
		"video_head_modulation.weight":         {2 * c.Dim, c.Dim},
		"final_linear_video.weight":            {c.LatentChannels, c.Dim},
		"final_norm_video.weight":              {c.Dim},
		"layers.0.proj.q.weight":               {c.Dim, c.Dim},
		"layers.0.proj.ffn_up_gate.weight":     {2 * c.FFN, c.Dim},
		"layers.0.proj.ffn_down.weight":        {c.Dim, c.FFN},
		"layers.0.q_norm.weight":               {dh},
		"text_embedder.blocks.0.qkv.weight":    {3 * c.Dim, c.Dim},
		"text_embedder.blocks.0.ffn_up.weight": {c.FFN, c.Dim},
	} {
		info, ok := d.weights.Info(name)
		if !ok {
			return fmt.Errorf("no tensor %s", name)
		}
		if !slices.Equal(info.Shape, shape) {
			return fmt.Errorf("%s has shape %v, want %v", name, info.Shape, shape)
		}
	}
	if c.Dim%c.Heads != 0 || dh%8 != 0 {
		return fmt.Errorf("%d heads of %d features; RoPE needs a multiple of 8 per head", c.Heads, c.Dim)
	}
	ones := array.MakeAF32(c.Dim)
	for i := range ones.V {
		ones.V[i] = 1
	}
	d.ones = autograd.Concrete(ones)
	return nil
}

// Close releases the accelerator memory and unmaps the checkpoint.
func (d *DiT) Close() {
	d.weights.Reset()
	var roots []*autograd.Value
	for _, g := range d.graphs {
		roots = append(roots, g.mod, g.head, g.x, g.final, g.block.out)
	}
	autograd.Free(roots)
	d.inf.Close()
	d.weights.Close()
}

// ditGraphs are the graphs for one forward pass at one size: the embedders, a
// block, and the final layer. The block graph runs once per block, with that
// block's weights loaded.
type ditGraphs struct {
	// Inputs, set for each forward pass.
	img, txt, temb *autograd.Value

	mod  *autograd.Value // the blocks' modulation, (6, Dim)
	head *autograd.Value // the final layer's, (2, Dim)
	x    *autograd.Value // the embedded image and text, (H*W + T, Dim)

	block blockGraph

	final *autograd.Value // the final layer's output, from block.x, (H*W, LatentChannels)
}

// blockGraph is the graph of a block, over a sequence of tokens.
type blockGraph struct {
	x, mod *autograd.Value // copied from out and ditGraphs.mod
	out    *autograd.Value
}

func input(shape ...int) *autograd.Value { return autograd.Concrete(array.MakeAF32(shape...)) }

// graphsFor returns the graphs for an h x w latent and tt text tokens,
// building them the first time.
func (d *DiT) graphsFor(h, w, tt int) *ditGraphs {
	key := [3]int{h, w, tt}
	if g, ok := d.graphs[key]; ok {
		return g
	}
	// The new graphs' tensors need room.
	d.weights.Reset()
	c := d.Config
	ti := h * w
	g := &ditGraphs{
		img:  input(ti, c.LatentChannels),
		txt:  input(tt, c.TextDim),
		temb: input(1, c.FreqDim),
	}
	leaf := func(name string) *autograd.Value { return d.weights.Leaf(d.resident, "", name) }
	linear := func(x *autograd.Value, name string) *autograd.Value {
		b := (*autograd.Value)(nil)
		if _, ok := d.weights.Info(name + ".bias"); ok {
			b = leaf(name + ".bias")
		}
		return autograd.Linear(x, leaf(name+".weight"), b)
	}

	// The timestep's embedding, and the modulations from it.
	t := linear(autograd.Activate(act.SiLU, linear(g.temb, "time_embedding.0")), "time_embedding.2")
	g.mod = autograd.Reshape(linear(t, "shared_block_modulation"), 6, c.Dim)
	g.head = autograd.Reshape(linear(t, "video_head_modulation"), 2, c.Dim)

	// The image tokens come first, then the text. RoPE positions are on
	// four axes: the image's are (0, T, row, column), with its centre at
	// row and column 0, and text token i's are (0, i, 0, 0).
	pos := make([][4]float32, ti+tt)
	for i := range ti {
		pos[i] = [4]float32{0, float32(tt), float32(i/w) - float32(h-1)/2, float32(i%w) - float32(w-1)/2}
	}
	for i := range tt {
		pos[ti+i] = [4]float32{0, float32(i), 0, 0}
	}
	cos, sin := ropeTables(c, pos)
	textCos, textSin := ropeTables(c, pos[ti:])

	text := linear(g.txt, "text_embedder.proj")
	for i := range textBlocks {
		text = d.textBlock(text, fmt.Sprintf("text_embedder.blocks.%d.", i), textCos, textSin)
	}
	g.x = autograd.Concat(0, linear(g.img, "video_embedder"), text)

	g.block = d.buildBlock(ti+tt, cos, sin)

	// The final layer, on the image tokens.
	parts := autograd.Split(g.head, 0, 1, 1)
	shift, scale := autograd.Reshape(parts[0], c.Dim), autograd.Reshape(parts[1], c.Dim)
	x := autograd.RMSNorm(autograd.Slice(g.block.x, 0, 0, ti), leaf("final_norm_video.weight"), normEps)
	g.final = linear(autograd.Add(d.modulate(x, scale), shift), "final_linear_video")

	d.graphs[key] = g
	return g
}

// modulate is x * (1 + scale).
func (d *DiT) modulate(x, scale *autograd.Value) *autograd.Value {
	return autograd.Mul(x, autograd.Add(scale, d.ones))
}

// situ is MOSS-Image's gated activation.
func situ(hidden, gate *autograd.Value) *autograd.Value {
	return autograd.Mul(autograd.Activate(act.SiTUGate, gate), autograd.Activate(act.SiTUValue, hidden))
}

// attention is self-attention over the n tokens of qkv, each (n, Dim), with
// the queries and keys normalized and rotated.
//
// Its RoPE rotates features j and j + headDim/2 of each head together, and
// Rope adjacent ones. So the queries and keys are permuted to put those pairs
// together before Rope. Attention only uses their dot products, which the
// order doesn't change, so they're not permuted back.
func (d *DiT) attention(q, k, v, qNorm, kNorm, cos, sin *autograd.Value) *autograd.Value {
	c := d.Config
	n, dh := q.Shape[0], c.headDim()
	rope := func(x, norm *autograd.Value) *autograd.Value {
		x = autograd.RMSNorm(autograd.Reshape(x, n, c.Heads, dh), norm, normEps)
		x = autograd.Permute(autograd.Reshape(x, n, c.Heads, 2, dh/2), 0, 1, 3, 2)
		return autograd.Rope(autograd.Reshape(x, n, c.Heads, dh), cos, sin)
	}
	// (n, Heads, dh) -> (1, Heads, n, dh)
	heads := func(x *autograd.Value) *autograd.Value {
		return autograd.Permute(autograd.Reshape(x, 1, n, c.Heads, dh), 0, 2, 1, 3)
	}
	o := autograd.FusedAttention(heads(rope(q, qNorm)), heads(rope(k, kNorm)), heads(v), float32(1/math.Sqrt(float64(dh))))
	return autograd.Reshape(autograd.Permute(o, 0, 2, 1, 3), n, c.Dim)
}

// textBlock refines the text tokens x, without modulation.
func (d *DiT) textBlock(x *autograd.Value, prefix string, cos, sin *autograd.Value) *autograd.Value {
	c := d.Config
	// The leaves are by suffix, so the suffixes include the block's name.
	leaf := func(name string) *autograd.Value { return d.weights.Leaf(d.resident, "", prefix+name) }
	linear := func(x *autograd.Value, name string) *autograd.Value {
		return autograd.Linear(x, leaf(name+".weight"), leaf(name+".bias"))
	}
	qkv := autograd.Split(linear(autograd.RMSNorm(x, leaf("norm1.weight"), normEps), "qkv"), 1, c.Dim, c.Dim, c.Dim)
	x = autograd.Add(x, linear(d.attention(qkv[0], qkv[1], qkv[2], leaf("q_norm.weight"), leaf("k_norm.weight"), cos, sin), "proj"))
	y := autograd.RMSNorm(x, leaf("norm2.weight"), normEps)
	return autograd.Add(x, linear(situ(linear(y, "ffn_up"), linear(y, "ffn_gate")), "ffn_down"))
}

// buildBlock builds a block over n tokens.
func (d *DiT) buildBlock(n int, cos, sin *autograd.Value) blockGraph {
	c := d.Config
	leaf := func(suffix string) *autograd.Value { return d.weights.Leaf(d.block, "layers.0.", suffix) }
	linear := func(x *autograd.Value, name string) *autograd.Value {
		return autograd.Linear(x, leaf("proj."+name+".weight"), nil)
	}
	b := blockGraph{x: input(n, c.Dim), mod: input(6, c.Dim)}
	mod := autograd.Split(b.mod, 0, 1, 1, 1, 1, 1, 1)
	for i, m := range mod {
		mod[i] = autograd.Reshape(m, c.Dim)
	}
	shiftA, scaleA, gateA, shiftF, scaleF, gateF := mod[0], mod[1], mod[2], mod[3], mod[4], mod[5]

	y := autograd.Add(d.modulate(autograd.RMSNorm(b.x, leaf("norm1.weight"), normEps), scaleA), shiftA)
	a := d.attention(linear(y, "q"), linear(y, "k"), linear(y, "v"), leaf("q_norm.weight"), leaf("k_norm.weight"), cos, sin)
	x := autograd.Add(b.x, autograd.Mul(linear(a, "o"), gateA))

	y = autograd.Add(d.modulate(autograd.RMSNorm(x, leaf("norm2.weight"), normEps), scaleF), shiftF)
	hg := autograd.Split(linear(y, "ffn_up_gate"), 1, c.FFN, c.FFN)
	b.out = autograd.Add(x, autograd.Mul(linear(situ(hg[0], hg[1]), "ffn_down"), gateF))
	return b
}

// ropeTables returns the rotations of tokens at the given positions, (n,
// headDim/2), for the features as attention permutes them: pair j is rotated
// by an angle on axis j / (headDim/8), with band j % (headDim/8). As in
// PyTorch, the bands, angles, and their cosines and sines are float32.
func ropeTables(c DiTConfig, pos [][4]float32) (cos, sin *autograd.Value) {
	nb := c.headDim() / 8
	bands := make([]float32, nb)
	for k := range bands {
		bands[k] = float32(1 / math.Pow(c.RopeBase, float64(float32(k)/float32(nb))))
	}
	half := c.headDim() / 2
	ct, st := array.MakeAF32(len(pos), half), array.MakeAF32(len(pos), half)
	for t, p := range pos {
		for j := range half {
			a := float64(p[j/nb] * bands[j%nb])
			ct.V[t*half+j], st.V[t*half+j] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	return autograd.Concrete(ct), autograd.Concrete(st)
}

// timestepEmbedding is the sinusoidal embedding of the timestep t, in
// [0, 1000]: cosines, then sines, of t * 10000^(-i/half), computed in float64.
func timestepEmbedding(t float32, dim int) []float32 {
	half := dim / 2
	out := make([]float32, dim)
	for i := range half {
		phase := float64(t) * math.Pow(10000, -float64(i)/float64(half))
		out[i], out[half+i] = float32(math.Cos(phase)), float32(math.Sin(phase))
	}
	return out
}

// Forward runs the transformer once, predicting the flow (velocity) for a
// noisy latent:
//   - latent: (LatentChannels, H, W)
//   - txt: the text encoder's output, (T, TextDim)
//   - timestep: the noise level, sigma, times 1000
//   - skip: blocks to leave out, by index from 0, for skip-layer guidance
//
// The result has latent's shape.
func (d *DiT) Forward(latent, txt *array.AF32, timestep float32, skip ...int) (*array.AF32, error) {
	c := d.Config
	if len(latent.Shape) != 3 || latent.Shape[0] != c.LatentChannels || len(latent.V) == 0 {
		return nil, fmt.Errorf("latent has shape %v, want (%d, H, W)", latent.Shape, c.LatentChannels)
	}
	if len(txt.Shape) != 2 || txt.Shape[0] == 0 || txt.Shape[1] != c.TextDim {
		return nil, fmt.Errorf("txt has shape %v, want (T, %d)", txt.Shape, c.TextDim)
	}
	for _, i := range skip {
		if i < 0 || i >= c.Layers {
			return nil, fmt.Errorf("can't skip block %d of %d", i, c.Layers)
		}
	}
	h, w := latent.Shape[1], latent.Shape[2]
	g := d.graphsFor(h, w, txt.Shape[0])

	// (C, H, W) to (H*W, C).
	img := array.MakeAF32(h*w, c.LatentChannels)
	for ch := range c.LatentChannels {
		for p := range h * w {
			img.V[p*c.LatentChannels+ch] = latent.V[ch*h*w+p]
		}
	}
	for _, in := range []struct {
		v *autograd.Value
		a *array.AF32
	}{
		{g.img, img},
		{g.txt, txt},
		{g.temb, &array.AF32{V: timestepEmbedding(timestep, c.FreqDim), Shape: []int{1, c.FreqDim}}},
	} {
		if err := in.v.Set(d.acc, in.a); err != nil {
			return nil, err
		}
	}
	if err := d.inf.Infer([]*autograd.Value{g.mod, g.head, g.x}); err != nil {
		return nil, fmt.Errorf("embedders: %w", err)
	}
	if d.Trace != nil {
		text := autograd.Concrete(array.MakeAF32(txt.Shape[0], c.Dim))
		defer autograd.Release(text)
		if err := text.Set(d.acc, array.MakeAF32(text.Shape...)); err != nil {
			return nil, err
		}
		if err := d.acc.Slice(g.x.Y, text.Y, 0, h*w, false); err != nil {
			return nil, err
		}
		if err := d.Trace("text", text); err != nil {
			return nil, err
		}
	}

	// The block's inputs are copied into, so they must be allocated first.
	for _, v := range []*autograd.Value{g.block.x, g.block.mod} {
		if v.Y == nil {
			if err := v.Set(d.acc, array.MakeAF32(v.Shape...)); err != nil {
				return nil, err
			}
		}
	}
	for _, c := range [][2]*autograd.Value{{g.block.x, g.x}, {g.block.mod, g.mod}} {
		if err := d.acc.Copy(c[0].Y, c[1].Y); err != nil {
			return nil, err
		}
	}
	for i := range c.Layers {
		if slices.Contains(skip, i) {
			continue
		}
		name := fmt.Sprintf("layers.%d", i)
		if err := d.weights.LoadBlock(d.block, name+"."); err != nil {
			return nil, err
		}
		if err := d.inf.Infer([]*autograd.Value{g.block.out}); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if err := d.acc.Copy(g.block.x.Y, g.block.out.Y); err != nil {
			return nil, err
		}
		if d.Trace != nil {
			if err := d.Trace(name, g.block.x); err != nil {
				return nil, err
			}
		}
	}

	if err := d.inf.Infer([]*autograd.Value{g.final}); err != nil {
		return nil, fmt.Errorf("final layer: %w", err)
	}
	out := array.MakeAF32(g.final.Shape...)
	if err := g.final.Get(out); err != nil {
		return nil, err
	}
	d.weights.PassDone()
	// (H*W, C) to (C, H, W).
	v := array.MakeAF32(c.LatentChannels, h, w)
	for p := range h * w {
		for ch := range c.LatentChannels {
			v.V[ch*h*w+p] = out.V[p*c.LatentChannels+ch]
		}
	}
	return v, nil
}
