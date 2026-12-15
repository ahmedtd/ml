// Package zimage runs Z-Image and Z-Image-Turbo, Tongyi-MAI's text-to-image
// models: their prompt encoding (with Qwen3-4B), their transformer, and their
// sampler. It follows ComfyUI's implementation (comfy/ldm/lumina/model.py),
// and uses Flux's VAE, from package flux.
package zimage

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/ahmedtd/ml/models/flux"
	"github.com/ahmedtd/ml/models/internal/stream"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// DiTConfig describes a Z-Image transformer.
type DiTConfig struct {
	Hidden   int // width of the tokens
	Heads    int
	Layers   int // blocks over the text and image together
	Refiners int // blocks over the text alone, and over the image alone

	LatentChannels int // channels of the VAE latent
	PatchSize      int // latent pixels per token, along each axis
	ContextIn      int // width of the text encoder's output
	TimeEmbed      int // width of the timestep's embedding

	AxesDim   [3]int  // RoPE dimensions per position axis; they sum to the head size
	Theta     float64 // RoPE base
	PadTokens int     // text and image are each padded to a multiple of this many tokens
}

// Turbo is Z-Image-Turbo's configuration, and Z-Image's.
var Turbo = DiTConfig{
	Hidden:         3840,
	Heads:          30,
	Layers:         30,
	Refiners:       2,
	LatentChannels: 16,
	PatchSize:      2,
	ContextIn:      2560,
	TimeEmbed:      256,
	AxesDim:        [3]int{32, 48, 48},
	Theta:          256,
	PadTokens:      32,
}

// patchFeatures is the number of latent values per image token.
func (c DiTConfig) patchFeatures() int { return c.LatentChannels * c.PatchSize * c.PatchSize }

func (c DiTConfig) headDim() int { return c.Hidden / c.Heads }

// padded returns n rounded up to a multiple of PadTokens.
func (c DiTConfig) padded(n int) int { return (n + c.PadTokens - 1) / c.PadTokens * c.PadTokens }

const (
	// normEps is the epsilon of the blocks' RMSNorms.
	normEps = 1e-5

	// qkNormEps is the epsilon of the RMSNorms of the queries and keys. As
	// for Flux, ComfyUI leaves it at PyTorch's default, the machine epsilon.
	qkNormEps = 0x1p-23

	// finalNormEps is the epsilon of the final layer's LayerNorm.
	finalNormEps = 1e-6
)

// The kinds of blocks, as the checkpoint names them.
const (
	contextRefiner = "context_refiner"
	noiseRefiner   = "noise_refiner"
	jointLayers    = "layers"
)

// DiT is a Z-Image transformer. Its blocks' weights are streamed from a
// memory-mapped checkpoint, or kept on the accelerator if they fit; see
// stream.Weights.
type DiT struct {
	Config DiTConfig

	// Trace, if set, is called with intermediate activations during
	// Forward: "t" (the timestep's embedding), "cap" and "img" (the
	// embedded and padded text and image), "context_refiner.N",
	// "noise_refiner.N", "layers.N" (text and image tokens together), and
	// "final" (image tokens). It's for tests. The values may be overwritten
	// after Trace returns.
	Trace func(name string, v *autograd.Value) error

	acc     toolbox.Accelerator
	weights *stream.Weights
	inf     *autograd.Inferrer

	resident map[string]*autograd.Value // embedder and final layer weights

	// block is one block's weights, by suffix. contextBlock is the same
	// values, without the modulation, which the context refiner doesn't
	// have. A single set does for all blocks, since they have the same
	// shapes.
	block, contextBlock map[string]*autograd.Value

	capPad, imgPad *array.AF32 // (1, Hidden): the padding tokens

	// fusedQKV says whether the attention's queries, keys and values are
	// one matrix, qkv, as in ComfyUI's checkpoints, rather than diffusers'
	// to_q, to_k and to_v.
	fusedQKV bool

	ones *autograd.Value // (Hidden) ones, for modulation's 1 + scale

	graphs map[[3]int]*ditGraphs // by the image's rows and columns of tokens, and text tokens
}

// LoadDiT maps the checkpoint at path and prepares the model on acc. The file
// stays mapped until Close. Its weights may be BF16, F16 or (unscaled)
// F8_E4M3. path is ComfyUI's file, whose tensor names may be prefixed with
// "model.diffusion_model.", or the transformer directory of the diffusers
// release (Tongyi-MAI/Z-Image-Turbo).
func LoadDiT(acc toolbox.Accelerator, path string, cfg DiTConfig) (*DiT, error) {
	weights, err := stream.Open(acc, path)
	if err != nil {
		return nil, err
	}
	d := &DiT{
		Config:       cfg,
		acc:          acc,
		weights:      weights,
		inf:          autograd.NewInferrer(acc),
		resident:     map[string]*autograd.Value{},
		block:        map[string]*autograd.Value{},
		contextBlock: map[string]*autograd.Value{},
		graphs:       map[[3]int]*ditGraphs{},
	}
	if err := d.init(); err != nil {
		d.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return d, nil
}

// init checks that the checkpoint has the configured model, and reads what's
// used on the host.
func (d *DiT) init() error {
	c := d.Config
	if !d.weights.FindPrefix("cap_embedder.1.weight") {
		return fmt.Errorf("not a Z-Image diffusion model: no tensor cap_embedder.1.weight")
	}
	if err := d.alias(); err != nil {
		return err
	}
	_, d.fusedQKV = d.weights.Info(jointLayers + ".0.attention.qkv.weight")
	qkv := []struct {
		suffix string
		shape  []int
	}{{"attention.qkv.weight", []int{3 * c.Hidden, c.Hidden}}}
	if !d.fusedQKV {
		qkv = qkv[:0]
		for _, p := range []string{"to_q", "to_k", "to_v"} {
			qkv = append(qkv, struct {
				suffix string
				shape  []int
			}{"attention." + p + ".weight", []int{c.Hidden, c.Hidden}})
		}
	}
	if err := d.weights.CheckFormats(); err != nil {
		return err
	}
	for _, b := range []struct {
		kind string
		n    int
	}{{contextRefiner, c.Refiners}, {noiseRefiner, c.Refiners}, {jointLayers, c.Layers}} {
		if err := d.weights.CheckBlocks(b.kind, b.n); err != nil {
			return err
		}
	}
	// All blocks are loaded into the same leaves.
	for _, w := range append(qkv, []struct {
		suffix string
		shape  []int
	}{
		{"attention.out.weight", []int{c.Hidden, c.Hidden}},
		{"feed_forward.w1.weight", nil},
		{"feed_forward.w2.weight", nil},
		{"feed_forward.w3.weight", nil},
		{"adaLN_modulation.0.weight", []int{4 * c.Hidden, c.TimeEmbed}},
	}...) {
		first, ok := d.weights.Info(jointLayers + ".0." + w.suffix)
		if !ok {
			return fmt.Errorf("no tensor %s.0.%s", jointLayers, w.suffix)
		}
		if w.shape != nil && !slices.Equal(first.Shape, w.shape) {
			return fmt.Errorf("%s.0.%s is %v, want %v", jointLayers, w.suffix, first.Shape, w.shape)
		}
		for _, kind := range []string{contextRefiner, noiseRefiner} {
			if kind == contextRefiner && w.suffix == "adaLN_modulation.0.weight" {
				continue
			}
			name := kind + ".0." + w.suffix
			info, ok := d.weights.Info(name)
			if !ok || info.DType != first.DType || !slices.Equal(info.Shape, first.Shape) {
				return fmt.Errorf("%s is %s%v, want %s%v as in %s", name, info.DType, info.Shape, first.DType, first.Shape, jointLayers)
			}
		}
	}

	var err error
	if d.capPad, err = d.weights.ReadAF32("cap_pad_token"); err != nil {
		return err
	}
	if d.imgPad, err = d.weights.ReadAF32("x_pad_token"); err != nil {
		return err
	}
	for _, p := range []*array.AF32{d.capPad, d.imgPad} {
		if err := array.CheckShape("padding token", p, 1, c.Hidden); err != nil {
			return err
		}
	}
	ones := array.MakeAF32(c.Hidden)
	for i := range ones.V {
		ones.V[i] = 1
	}
	d.ones = autograd.Concrete(ones)
	return nil
}

// alias names the checkpoint's tensors as the model uses them, which are
// ComfyUI's. Diffusers' names some differently, and has the attention's
// queries, keys and values as separate to_q, to_k and to_v rather than
// ComfyUI's qkv, which the model uses as they are (see fusedQKV).
func (d *DiT) alias() error {
	var aliases [][2]string // name, source
	for _, name := range d.weights.Names() {
		if block, ok := strings.CutSuffix(name, ".attention.to_out.0.weight"); ok {
			aliases = append(aliases, [2]string{block + ".attention.out.weight", name})
			continue
		}
		if block, part, ok := strings.Cut(name, ".attention.norm_"); ok {
			aliases = append(aliases, [2]string{block + ".attention." + strings.TrimSuffix(part, ".weight") + "_norm.weight", name})
			continue
		}
		for _, p := range [][2]string{{"all_x_embedder.2-1.", "x_embedder."}, {"all_final_layer.2-1.", "final_layer."}} {
			if rest, ok := strings.CutPrefix(name, p[0]); ok {
				aliases = append(aliases, [2]string{p[1] + rest, name})
			}
		}
	}
	for _, a := range aliases {
		if err := d.weights.Alias(a[0], a[1]); err != nil {
			return err
		}
	}
	return nil
}

// Close releases the accelerator memory and unmaps the checkpoint.
func (d *DiT) Close() {
	d.weights.Reset()
	var roots []*autograd.Value
	for _, g := range d.graphs {
		roots = append(roots, g.t, g.capH, g.imgH, g.context.out, g.noise.out, g.joint.out, g.final)
	}
	autograd.Free(roots)
	d.inf.Close()
	d.weights.Close()
}

// ditGraphs are the graphs for one forward pass at one size: the embedders, a
// block of each kind, and the final layer. The block graphs are run once per
// block, with that block's weights loaded.
type ditGraphs struct {
	// Inputs, set for each forward pass.
	img, txt, temb *autograd.Value

	t          *autograd.Value // the timestep's embedding, (1, TimeEmbed)
	capH, imgH *autograd.Value // the embedded text and image, with padding

	context, noise, joint blockGraph

	final *autograd.Value // the final layer's output, from joint.x
}

// blockGraph is the graph of a block, over a sequence of T tokens.
type blockGraph struct {
	x   *autograd.Value // (T, Hidden), copied from out between blocks
	t   *autograd.Value // the timestep's embedding, or nil for the context refiner
	out *autograd.Value
}

func input(shape ...int) *autograd.Value { return autograd.Concrete(array.MakeAF32(shape...)) }

// graphsFor returns the graphs for an h x w grid of image tokens and tt text
// tokens, building them the first time.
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
		img:  input(ti, c.patchFeatures()),
		txt:  input(tt, c.ContextIn),
		temb: input(1, flux.TimestepDim),
	}

	// Embedders.
	leaf := func(name string) *autograd.Value { return d.weights.Leaf(d.resident, "", name) }
	linear := func(x *autograd.Value, name string) *autograd.Value {
		return autograd.Linear(x, leaf(name+".weight"), leaf(name+".bias"))
	}
	g.t = linear(autograd.Activate(act.SiLU, linear(g.temb, "t_embedder.mlp.0")), "t_embedder.mlp.2")
	g.capH = c.pad(linear(autograd.RMSNorm(g.txt, leaf("cap_embedder.0.weight"), normEps), "cap_embedder.1"), d.capPad)
	g.imgH = c.pad(linear(g.img, "x_embedder"), d.imgPad)

	// The blocks. Text token i is at position (i+1, 0, 0), including padding.
	// The image comes after the text on the first axis, and has its rows and
	// columns on the others. Its padding is at 0.
	nc, ni := g.capH.Shape[0], g.imgH.Shape[0]
	pos := make([][3]float64, nc+ni)
	for i := range nc {
		pos[i][0] = float64(i + 1)
	}
	for i := range ti {
		pos[nc+i] = [3]float64{float64(nc + 1), float64(i / w), float64(i % w)}
	}
	g.context = d.buildBlock(contextRefiner, pos[:nc])
	g.noise = d.buildBlock(noiseRefiner, pos[nc:])
	g.joint = d.buildBlock(jointLayers, pos)

	// The final layer, on the image tokens.
	scale := autograd.Reshape(linear(autograd.Activate(act.SiLU, g.joint.t), "final_layer.adaLN_modulation.1"), c.Hidden)
	x := autograd.Normalize(autograd.Slice(g.joint.x, 0, nc, ti), finalNormEps, true)
	g.final = linear(d.modulate(x, scale), "final_layer.linear")

	d.graphs[key] = g
	return g
}

// pad appends copies of token to x (T, Hidden), up to a multiple of PadTokens.
func (c DiTConfig) pad(x *autograd.Value, token *array.AF32) *autograd.Value {
	n := c.padded(x.Shape[0]) - x.Shape[0]
	if n == 0 {
		return x
	}
	return autograd.Concat(0, x, autograd.Concrete(&array.AF32{V: slices.Repeat(token.V, n), Shape: []int{n, c.Hidden}}))
}

// modulate is x * (1 + scale).
func (d *DiT) modulate(x, scale *autograd.Value) *autograd.Value {
	return autograd.Mul(x, autograd.Add(scale, d.ones))
}

// buildBlock builds a JointTransformerBlock over tokens at the given
// positions.
func (d *DiT) buildBlock(kind string, pos [][3]float64) blockGraph {
	c := d.Config
	t, dh := len(pos), c.headDim()
	leaf := func(suffix string) *autograd.Value { return d.weights.Leaf(d.block, kind+".0.", suffix) }
	linear := func(x *autograd.Value, name string) *autograd.Value {
		return autograd.Linear(x, leaf(name+".weight"), nil)
	}
	norm := func(x *autograd.Value, name string) *autograd.Value {
		return autograd.RMSNorm(x, leaf(name+".weight"), normEps)
	}
	cosTable, sinTable := flux.RopeTables(c.AxesDim, c.Theta, pos)
	cos, sin := autograd.Concrete(cosTable), autograd.Concrete(sinTable)

	attention := func(x *autograd.Value) *autograd.Value {
		// One matrix multiply is faster than three.
		var parts []*autograd.Value
		if d.fusedQKV {
			parts = autograd.Split(linear(x, "attention.qkv"), 1, c.Hidden, c.Hidden, c.Hidden)
		} else {
			for _, name := range []string{"attention.to_q", "attention.to_k", "attention.to_v"} {
				parts = append(parts, linear(x, name))
			}
		}
		for i, p := range parts {
			parts[i] = autograd.Reshape(p, t, c.Heads, dh)
		}
		q := autograd.Rope(autograd.RMSNorm(parts[0], leaf("attention.q_norm.weight"), qkNormEps), cos, sin)
		k := autograd.Rope(autograd.RMSNorm(parts[1], leaf("attention.k_norm.weight"), qkNormEps), cos, sin)
		// (T, H, Dh) -> (1, H, T, Dh)
		heads := func(x *autograd.Value) *autograd.Value {
			return autograd.Permute(autograd.Reshape(x, 1, t, c.Heads, dh), 0, 2, 1, 3)
		}
		o := autograd.FusedAttention(heads(q), heads(k), heads(parts[2]), float32(1/math.Sqrt(float64(dh))))
		return linear(autograd.Reshape(autograd.Permute(o, 0, 2, 1, 3), t, c.Hidden), "attention.out")
	}
	feedForward := func(x *autograd.Value) *autograd.Value {
		gated := autograd.Mul(autograd.Activate(act.SiLU, linear(x, "feed_forward.w1")), linear(x, "feed_forward.w3"))
		return linear(gated, "feed_forward.w2")
	}

	b := blockGraph{x: input(t, c.Hidden)}
	if kind == contextRefiner {
		x := autograd.Add(b.x, norm(attention(norm(b.x, "attention_norm1")), "attention_norm2"))
		b.out = autograd.Add(x, norm(feedForward(norm(x, "ffn_norm1")), "ffn_norm2"))
		maps.Copy(d.contextBlock, d.block)
		delete(d.contextBlock, "adaLN_modulation.0.weight")
		delete(d.contextBlock, "adaLN_modulation.0.bias")
		return b
	}
	b.t = input(1, c.TimeEmbed)
	mod := autograd.Split(autograd.Linear(b.t, leaf("adaLN_modulation.0.weight"), leaf("adaLN_modulation.0.bias")), 1, c.Hidden, c.Hidden, c.Hidden, c.Hidden)
	for i, m := range mod {
		mod[i] = autograd.Reshape(m, c.Hidden)
	}
	// residual is x + tanh(gate) * norm2(f(norm1(x) * (1 + scale))).
	residual := func(x *autograd.Value, name string, f func(*autograd.Value) *autograd.Value, scale, gate *autograd.Value) *autograd.Value {
		h := norm(f(d.modulate(norm(x, name+"1"), scale)), name+"2")
		return autograd.Add(x, autograd.Mul(h, autograd.Activate(act.Tanh, gate)))
	}
	x := residual(b.x, "attention_norm", attention, mod[0], mod[1])
	b.out = residual(x, "ffn_norm", feedForward, mod[2], mod[3])
	return b
}

// Forward runs the transformer once, predicting the flow (velocity) for a
// noisy latent:
//   - latent: (LatentChannels, H, W), with H and W multiples of PatchSize
//   - txt: the text encoder's output, (T, ContextIn)
//   - sigma: the noise level, in [0, 1]
//
// The result has latent's shape.
func (d *DiT) Forward(latent, txt *array.AF32, sigma float32) (*array.AF32, error) {
	c := d.Config
	img, err := patchify(latent, c)
	if err != nil {
		return nil, err
	}
	if len(txt.Shape) != 2 || txt.Shape[0] == 0 || txt.Shape[1] != c.ContextIn {
		return nil, fmt.Errorf("txt has shape %v, want (T, %d)", txt.Shape, c.ContextIn)
	}
	h, w := latent.Shape[1]/c.PatchSize, latent.Shape[2]/c.PatchSize
	g := d.graphsFor(h, w, txt.Shape[0])
	for _, in := range []struct {
		v *autograd.Value
		a *array.AF32
	}{
		{g.img, img},
		{g.txt, txt},
		// The model's time goes from 0 (noise) to 1 (image).
		{g.temb, &array.AF32{V: flux.TimestepEmbedding(1 - sigma), Shape: []int{1, flux.TimestepDim}}},
	} {
		if err := in.v.Set(d.acc, in.a); err != nil {
			return nil, err
		}
	}
	if err := d.inf.Infer([]*autograd.Value{g.t, g.capH, g.imgH}); err != nil {
		return nil, fmt.Errorf("embedders: %w", err)
	}
	if err := d.trace("t", g.t, "cap", g.capH, "img", g.imgH); err != nil {
		return nil, err
	}

	// The blocks' inputs are copied into, so they must be allocated first.
	for _, v := range []*autograd.Value{g.context.x, g.noise.x, g.noise.t, g.joint.x, g.joint.t} {
		if v.Y == nil {
			if err := v.Set(d.acc, array.MakeAF32(v.Shape...)); err != nil {
				return nil, err
			}
		}
	}
	for _, c := range [][2]*autograd.Value{{g.context.x, g.capH}, {g.noise.x, g.imgH}, {g.noise.t, g.t}, {g.joint.t, g.t}} {
		if err := d.acc.Copy(c[0].Y, c[1].Y); err != nil {
			return nil, err
		}
	}
	if err := d.runBlocks(contextRefiner, c.Refiners, d.contextBlock, g.context); err != nil {
		return nil, err
	}
	if err := d.runBlocks(noiseRefiner, c.Refiners, d.block, g.noise); err != nil {
		return nil, err
	}
	// The other blocks run on the text and image tokens together.
	if err := d.acc.SliceInto(g.context.x.Y, g.joint.x.Y, 0, 0, false); err != nil {
		return nil, err
	}
	if err := d.acc.SliceInto(g.noise.x.Y, g.joint.x.Y, 0, g.context.x.Shape[0], false); err != nil {
		return nil, err
	}
	if err := d.runBlocks(jointLayers, c.Layers, d.block, g.joint); err != nil {
		return nil, err
	}

	if err := d.inf.Infer([]*autograd.Value{g.final}); err != nil {
		return nil, fmt.Errorf("final layer: %w", err)
	}
	if err := d.trace("final", g.final); err != nil {
		return nil, err
	}
	out := array.MakeAF32(g.final.Shape...)
	if err := g.final.Get(out); err != nil {
		return nil, err
	}
	d.weights.PassDone()
	// The model predicts the direction from noise to image.
	for i, v := range out.V {
		out.V[i] = -v
	}
	return unpatchify(out, h, w, c), nil
}

// runBlocks runs n blocks of a kind on b.x, leaving the result there.
func (d *DiT) runBlocks(kind string, n int, leaves map[string]*autograd.Value, b blockGraph) error {
	for i := range n {
		name := fmt.Sprintf("%s.%d", kind, i)
		if err := d.weights.LoadBlock(leaves, name+"."); err != nil {
			return err
		}
		if err := d.inf.Infer([]*autograd.Value{b.out}); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if err := d.acc.Copy(b.x.Y, b.out.Y); err != nil {
			return err
		}
		if err := d.trace(name, b.x); err != nil {
			return err
		}
	}
	return nil
}

// trace calls d.Trace on (name, value) pairs.
func (d *DiT) trace(pairs ...any) error {
	if d.Trace == nil {
		return nil
	}
	for i := 0; i < len(pairs); i += 2 {
		if err := d.Trace(pairs[i].(string), pairs[i+1].(*autograd.Value)); err != nil {
			return err
		}
	}
	return nil
}

// patchify turns a latent (C, H, W) into tokens of p x p patches, (H/p * W/p,
// p*p*C). Unlike flux.Pack, it puts the channels last:
//
//	c (h ph) (w pw) -> (h w) (ph pw c)
func patchify(latent *array.AF32, c DiTConfig) (*array.AF32, error) {
	p := c.PatchSize
	if len(latent.Shape) != 3 || latent.Shape[0] != c.LatentChannels || latent.Shape[1]%p != 0 || latent.Shape[2]%p != 0 || len(latent.V) == 0 {
		return nil, fmt.Errorf("latent has shape %v, want (%d, H, W) with H and W multiples of %d", latent.Shape, c.LatentChannels, p)
	}
	out := array.MakeAF32(latent.Shape[1]/p*(latent.Shape[2]/p), c.patchFeatures())
	eachPatchValue(latent.Shape, p, func(i, j int) { out.V[j] = latent.V[i] })
	return out, nil
}

// unpatchify is the inverse of patchify, for an h x w grid of tokens.
func unpatchify(tokens *array.AF32, h, w int, c DiTConfig) *array.AF32 {
	out := array.MakeAF32(c.LatentChannels, h*c.PatchSize, w*c.PatchSize)
	eachPatchValue(out.Shape, c.PatchSize, func(i, j int) { out.V[i] = tokens.V[j] })
	return out
}

// eachPatchValue calls f with the index of each value in a latent of the given
// shape, and its index in the tokens.
func eachPatchValue(shape []int, p int, f func(latent, token int)) {
	C, H, W := shape[0], shape[1], shape[2]
	for c := range C {
		for y := range H {
			for x := range W {
				tok := y/p*(W/p) + x/p
				f((c*H+y)*W+x, ((tok*p+y%p)*p+x%p)*C+c)
			}
		}
	}
}
