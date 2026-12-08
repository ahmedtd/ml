package flux

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// DiTConfig describes a Flux transformer (the "diffusion model").
type DiTConfig struct {
	Hidden      int // width of the token streams
	Heads       int
	MLPHidden   int
	Depth       int // double-stream blocks
	DepthSingle int // single-stream blocks

	LatentChannels int // channels of the VAE latent
	PatchSize      int // latent pixels per token, along each axis
	VecIn          int // width of the pooled text vector (CLIP-L)
	ContextIn      int // width of the text tokens (T5-XXL)

	AxesDim  []int   // RoPE dimensions per position axis; they sum to the head size
	Theta    float64 // RoPE base
	Guidance bool    // whether the model takes a guidance value (Flux-dev)
}

// Dev is Flux-dev's configuration, as ComfyUI detects it.
var Dev = DiTConfig{
	Hidden:         3072,
	Heads:          24,
	MLPHidden:      12288,
	Depth:          19,
	DepthSingle:    38,
	LatentChannels: 16,
	PatchSize:      2,
	VecIn:          768,
	ContextIn:      4096,
	AxesDim:        []int{16, 56, 56},
	Theta:          10000,
	Guidance:       true,
}

// PatchFeatures is the width of a packed latent token.
func (c DiTConfig) PatchFeatures() int { return c.LatentChannels * c.PatchSize * c.PatchSize }

func (c DiTConfig) headDim() int { return c.Hidden / c.Heads }

const (
	// normEps is the epsilon of the LayerNorms in the blocks.
	normEps = 1e-6

	// qkNormEps is the epsilon of the RMSNorms of the queries and keys.
	// ComfyUI makes them with torch.nn.RMSNorm without an eps, which then
	// uses the machine epsilon of the input's type: this for float32.
	// (Black Forest Labs' reference code uses 1e-6.)
	qkNormEps = 0x1p-23
)

// DiT is a Flux transformer whose weights stay in a memory-mapped
// checkpoint on the host. The embedders and final layer are uploaded once;
// the blocks' weights are streamed to the accelerator, one block at a time,
// on every forward pass. Flux-dev's 23.8 GB of BF16 weights don't fit on a
// 16 GB GPU, and its 11.9 GB in fp8 barely do.
//
// From the second pass at a given size, when everything else has been
// allocated, as many blocks as fit are kept on the accelerator instead of
// being streamed again (if it can tell how much memory is available).
type DiT struct {
	Config DiTConfig

	// Trace, if set, is called with intermediate activations during
	// Forward: "img_in", "txt_in", "vec", "double.N.img", "double.N.txt",
	// "single.N" (txt and img tokens together), and "final". It's for
	// tests. The values may be overwritten after Trace returns.
	Trace func(name string, v *autograd.Value) error

	acc  toolbox.Accelerator
	file *array.MappedSafeTensors
	inf  *autograd.Inferrer

	prefix string // before every tensor name in file

	resident map[string]*autograd.Value // embedder and final layer weights
	double   map[string]*autograd.Value // one double block's weights, by suffix
	single   map[string]*autograd.Value // one single block's weights, by suffix

	// streamed are the block leaves' own tensors, which blocks are streamed
	// into. kept are the weights of the blocks that stay on acc, by block
	// prefix and suffix; a leaf's Y is set to them when that block runs.
	streamed map[*autograd.Value]tensor.Tensor
	kept     map[string]map[string]tensor.Tensor
	keep     bool // whether to keep more blocks: a whole pass has run with the latest graphs

	loras map[string]loraTensor // by layer and loraDown or loraUp; see SetLoRAs

	ones *autograd.Value // (Hidden) ones, for modulation's 1 + scale

	graphs map[[2]int]*ditGraphs // by (image tokens, text tokens)
}

// LoadDiT maps the checkpoint at path and prepares the model on acc. The
// file stays mapped until Close. Its weights may be BF16, F16 or (unscaled)
// F8_E4M3, and are stored that way on acc too; the computation is in
// float32. Tensor names are Black Forest Labs', optionally prefixed with
// "model.diffusion_model.".
func LoadDiT(acc toolbox.Accelerator, path string, cfg DiTConfig) (*DiT, error) {
	file, err := array.MapSafeTensors(path)
	if err != nil {
		return nil, err
	}
	d := &DiT{
		Config:   cfg,
		acc:      acc,
		file:     file,
		inf:      autograd.NewInferrer(acc),
		resident: map[string]*autograd.Value{},
		double:   map[string]*autograd.Value{},
		single:   map[string]*autograd.Value{},
		streamed: map[*autograd.Value]tensor.Tensor{},
		kept:     map[string]map[string]tensor.Tensor{},
		graphs:   map[[2]int]*ditGraphs{},
	}
	if err := d.checkTensors(); err != nil {
		d.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	ones := array.MakeAF32(cfg.Hidden)
	for i := range ones.V {
		ones.V[i] = 1
	}
	d.ones = autograd.Concrete(ones)
	return d, nil
}

// checkpointPrefix is put before every tensor name by some checkpoints, such
// as those saved by ComfyUI.
const checkpointPrefix = "model.diffusion_model."

// checkTensors finds the checkpoint's tensor name prefix, and verifies that
// it has the configured blocks, in formats that can be loaded.
func (d *DiT) checkTensors() error {
	has := func(name string) bool { _, ok := d.file.Tensors[d.prefix+name]; return ok }
	if !has("img_in.weight") {
		d.prefix = checkpointPrefix
		if !has("img_in.weight") {
			return fmt.Errorf("not a Flux diffusion model: no tensor img_in.weight or %simg_in.weight", checkpointPrefix)
		}
	}
	if has("guidance_in.in_layer.weight") != d.Config.Guidance {
		return fmt.Errorf("the checkpoint and the configuration differ on guidance (Flux-dev has guidance_in, Flux-schnell doesn't)")
	}
	for name := range d.file.Tensors {
		// Weights in these files are to be multiplied by a scale stored
		// beside them, so loading them as they are would be wrong.
		if strings.HasSuffix(name, "scaled_fp8") || strings.HasSuffix(name, ".scale_weight") || strings.HasSuffix(name, ".comfy_quant") {
			return fmt.Errorf("scaled or quantized checkpoints aren't supported (it has a tensor %s)", name)
		}
	}
	for _, c := range []struct {
		kind, last string
		n          int
	}{{"double_blocks", "img_attn.qkv.weight", d.Config.Depth}, {"single_blocks", "linear1.weight", d.Config.DepthSingle}} {
		if !has(fmt.Sprintf("%s.%d.%s", c.kind, c.n-1, c.last)) || has(fmt.Sprintf("%s.%d.%s", c.kind, c.n, c.last)) {
			return fmt.Errorf("checkpoint doesn't have exactly %d %s", c.n, c.kind)
		}
		// All blocks of a kind are loaded into the first one's tensors.
		first := fmt.Sprintf("%s%s.0.", d.prefix, c.kind)
		for name, info := range d.file.Tensors {
			suffix, ok := strings.CutPrefix(name, first)
			if !ok {
				continue
			}
			for i := range c.n {
				other := fmt.Sprintf("%s%s.%d.%s", d.prefix, c.kind, i, suffix)
				o, ok := d.file.Tensors[other]
				if !ok {
					return fmt.Errorf("no tensor %s", other)
				}
				if !slices.Equal(o.Shape, info.Shape) || len(o.Shape) == 2 && o.DType != info.DType {
					return fmt.Errorf("%s is %s%v, but %s is %s%v", other, o.DType, o.Shape, name, info.DType, info.Shape)
				}
			}
		}
	}
	for name, info := range d.file.Tensors {
		if !strings.HasPrefix(name, d.prefix) || len(info.Shape) != 2 {
			continue
		}
		switch info.DType {
		case "BF16", "F16", "F8_E4M3":
		default:
			return fmt.Errorf("%s is %s; only BF16, F16 and F8_E4M3 weights are supported", name, info.DType)
		}
	}
	return nil
}

// Close releases the accelerator memory and unmaps the checkpoint.
func (d *DiT) Close() {
	d.freeKept()
	var roots []*autograd.Value
	for _, g := range d.graphs {
		roots = append(roots, g.roots()...)
	}
	autograd.Free(roots)
	d.inf.Close()
	d.file.Close()
}

// weight returns the leaf for a checkpoint tensor: as stored (16-bit or
// 8-bit) for matrices, which are the bulk of the weights, and F32 for vectors (biases and norm
// scales). Its initial value is the tensor named prefix+suffix; for a
// streamed block, other blocks' values are loaded into it with loadBlock.
func (d *DiT) weight(leaves map[string]*autograd.Value, prefix, suffix string) *autograd.Value {
	if v, ok := leaves[suffix]; ok {
		return v
	}
	if t, ok := d.loras[prefix+suffix]; ok {
		v := autograd.Concrete16(tensor.BF16, t.bits, t.shape...)
		leaves[suffix] = v
		return v
	}
	name := d.prefix + prefix + suffix
	info, ok := d.file.Tensors[name]
	if !ok {
		panic(fmt.Sprintf("flux: checkpoint has no tensor %q", name))
	}
	var v *autograd.Value
	if len(info.Shape) == 2 && info.DType == "F8_E4M3" {
		bits, err := d.file.View8(name)
		if err != nil {
			panic(fmt.Sprintf("flux: %v", err))
		}
		v = autograd.Concrete8(bits, info.Shape...)
	} else if len(info.Shape) == 2 {
		bits, dtype, err := d.file.View16(name)
		if err != nil {
			panic(fmt.Sprintf("flux: %v", err))
		}
		v = autograd.Concrete16(dtypeOf(dtype), bits, info.Shape...)
	} else {
		a, err := d.file.ReadAF32(name)
		if err != nil {
			panic(fmt.Sprintf("flux: %v", err))
		}
		v = autograd.Concrete(a)
	}
	leaves[suffix] = v
	return v
}

func dtypeOf(safetensorsDType string) tensor.DType {
	if safetensorsDType == "BF16" {
		return tensor.BF16
	}
	return tensor.F16
}

// minAvailable is how much accelerator memory to leave for other programs
// when keeping blocks.
const minAvailable = 1 << 30

// canKeep reports whether there's room to keep another block, with the given
// leaves.
func (d *DiT) canKeep(leaves map[string]*autograd.Value) bool {
	m, ok := d.acc.(interface{ AvailableMemory() (uint64, bool) })
	if !ok || !d.keep {
		return false
	}
	available, ok := m.AvailableMemory()
	size := uint64(minAvailable)
	for _, v := range leaves {
		n := uint64(tensor.Size(v.Shape))
		switch {
		case v.Init8 != nil:
			size += n
		case v.Init16Type.Is16():
			size += 2 * n
		default:
			size += 4 * n
		}
	}
	return ok && available >= size
}

// freeKept frees the blocks that were kept on the accelerator.
func (d *DiT) freeKept() {
	for v, t := range d.streamed {
		v.Y = t
	}
	for _, ts := range d.kept {
		for _, t := range ts {
			d.acc.Free(t)
		}
	}
	clear(d.kept)
}

// loadBlock sets leaves to the block's weights, the tensors named
// prefix+suffix: it uploads them, unless they were kept on the accelerator.
func (d *DiT) loadBlock(leaves map[string]*autograd.Value, prefix string) error {
	if ts, ok := d.kept[prefix]; ok {
		for suffix, v := range leaves {
			v.Y = ts[suffix]
		}
		return nil
	}
	for _, v := range leaves {
		v.Y = d.streamed[v]
	}
	if !d.canKeep(leaves) {
		if err := d.uploadBlock(leaves, prefix); err != nil {
			return err
		}
		for _, v := range leaves {
			d.streamed[v] = v.Y
		}
		return nil
	}
	ts, err := d.allocBlock(leaves)
	if err != nil {
		// There's less room than it seemed, so stream the rest of this pass.
		d.keep = false
		return d.uploadBlock(leaves, prefix)
	}
	for suffix, v := range leaves {
		v.Y = ts[suffix]
	}
	d.kept[prefix] = ts
	if err := d.uploadBlock(leaves, prefix); err != nil {
		d.freeKept() // the block is incomplete
		return err
	}
	return nil
}

// allocBlock allocates another set of tensors for leaves, by suffix.
func (d *DiT) allocBlock(leaves map[string]*autograd.Value) (map[string]tensor.Tensor, error) {
	ts := map[string]tensor.Tensor{}
	for suffix, v := range leaves {
		var t tensor.Tensor
		var err error
		switch dtype := v.Y.DType(); {
		case dtype == tensor.F8E4M3:
			t, err = d.acc.Alloc8(v.Shape...)
		case dtype.Is16():
			t, err = d.acc.Alloc16(dtype, v.Shape...)
		default:
			t, err = d.acc.Alloc(v.Shape...)
		}
		if err != nil {
			for _, t := range ts {
				d.acc.Free(t)
			}
			return nil, err
		}
		ts[suffix] = t
	}
	return ts, nil
}

// uploadBlock uploads the tensors named prefix+suffix, and the block's LoRAs,
// into leaves.
func (d *DiT) uploadBlock(leaves map[string]*autograd.Value, prefix string) error {
	for suffix, v := range leaves {
		name := d.prefix + prefix + suffix
		if t, ok := d.loras[prefix+suffix]; ok {
			if err := v.Set16(d.acc, t.bits); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		} else if v.Init8 != nil {
			bits, err := d.file.View8(name)
			if err != nil {
				return err
			}
			if err := v.Set8(d.acc, bits); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		} else if v.Init16Type.Is16() {
			bits, _, err := d.file.View16(name)
			if err != nil {
				return err
			}
			if err := v.Set16(d.acc, bits); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		} else {
			a, err := d.file.ReadAF32(name)
			if err != nil {
				return err
			}
			if err := v.Set(d.acc, a); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		}
	}
	return nil
}

// ditGraphs are the graphs for one forward pass at one size: the
// embedders, a double block, a single block, and the final layer. The
// block graphs are run once per block, with that block's weights loaded.
type ditGraphs struct {
	ti, tt int

	// Inputs, set for each forward pass.
	img, txt, temb, gemb, y *autograd.Value
	cos, sin                *autograd.Value

	// The embedders' outputs.
	imgH, txtH, vec, svec *autograd.Value

	// A double block, whose inputs are copied from its outputs between
	// blocks.
	dImg, dTxt, dSvec *autograd.Value
	dImgOut, dTxtOut  *autograd.Value
	sX, sSvec, sXOut  *autograd.Value // a single block, likewise
	fX, fSvec, fOut   *autograd.Value // the final layer
}

func (g *ditGraphs) roots() []*autograd.Value {
	return []*autograd.Value{g.imgH, g.txtH, g.vec, g.svec, g.dImgOut, g.dTxtOut, g.sXOut, g.fOut}
}

func input(shape ...int) *autograd.Value {
	return autograd.Concrete(array.MakeAF32(shape...))
}

// graphsFor returns the graphs for ti image tokens and tt text tokens,
// building them the first time.
func (d *DiT) graphsFor(ti, tt int) *ditGraphs {
	key := [2]int{ti, tt}
	if g, ok := d.graphs[key]; ok {
		return g
	}
	// The new graphs' tensors need room.
	d.freeKept()
	d.keep = false
	c := d.Config
	g := &ditGraphs{
		ti: ti, tt: tt,
		img:  input(ti, c.PatchFeatures()),
		txt:  input(tt, c.ContextIn),
		temb: input(1, timestepDim),
		gemb: input(1, timestepDim),
		y:    input(1, c.VecIn),
		cos:  input(tt+ti, c.headDim()/2),
		sin:  input(tt+ti, c.headDim()/2),
	}

	// Embedders.
	linear := func(x *autograd.Value, p string) *autograd.Value { return d.linear(d.resident, "", p, x) }
	mlp := func(x *autograd.Value, p string) *autograd.Value {
		return linear(autograd.Activate(act.SiLU, linear(x, p+".in_layer")), p+".out_layer")
	}
	g.vec = mlp(g.temb, "time_in")
	if c.Guidance {
		g.vec = autograd.Add(g.vec, mlp(g.gemb, "guidance_in"))
	}
	g.vec = autograd.Add(g.vec, mlp(g.y, "vector_in"))
	g.svec = autograd.Activate(act.SiLU, g.vec)
	g.imgH = linear(g.img, "img_in")
	g.txtH = linear(g.txt, "txt_in")

	// A double block.
	g.dImg, g.dTxt, g.dSvec = input(ti, c.Hidden), input(tt, c.Hidden), input(1, c.Hidden)
	g.dImgOut, g.dTxtOut = d.doubleBlock(g, g.dImg, g.dTxt, g.dSvec)

	// A single block.
	g.sX, g.sSvec = input(tt+ti, c.Hidden), input(1, c.Hidden)
	g.sXOut = d.singleBlock(g, g.sX, g.sSvec)

	// The final layer, on the image tokens.
	g.fX, g.fSvec = input(tt+ti, c.Hidden), input(1, c.Hidden)
	mod := d.chunks(linear(g.fSvec, "final_layer.adaLN_modulation.1"), 2)
	h := d.modulate(autograd.Slice(g.fX, 0, tt, ti), mod[0], mod[1])
	g.fOut = linear(h, "final_layer.linear")

	d.graphs[key] = g
	return g
}

// modulate is LayerNorm without affine, then x * (1 + scale) + shift.
func (d *DiT) modulate(x, shift, scale *autograd.Value) *autograd.Value {
	return autograd.Add(autograd.Mul(autograd.Normalize(x, normEps, true), autograd.Add(scale, d.ones)), shift)
}

// chunks splits a modulation's output (1, n*Hidden) into n vectors
// (Hidden).
func (d *DiT) chunks(m *autograd.Value, n int) []*autograd.Value {
	h := d.Config.Hidden
	sizes := make([]int, n)
	for i := range sizes {
		sizes[i] = h
	}
	parts := autograd.Split(m, 1, sizes...)
	for i := range parts {
		parts[i] = autograd.Reshape(parts[i], h)
	}
	return parts
}

// qkv splits fused projections (T, 3*Hidden) into q, k, v (T, Heads, Dh),
// with q and k RMS-normalized per head.
func (d *DiT) qkv(x *autograd.Value, qScale, kScale *autograd.Value) (q, k, v *autograd.Value) {
	c := d.Config
	t := x.Shape[0]
	parts := autograd.Split(x, 1, c.Hidden, c.Hidden, c.Hidden)
	heads := func(x *autograd.Value) *autograd.Value { return autograd.Reshape(x, t, c.Heads, c.headDim()) }
	q = autograd.RMSNorm(heads(parts[0]), qScale, qkNormEps)
	k = autograd.RMSNorm(heads(parts[1]), kScale, qkNormEps)
	return q, k, heads(parts[2])
}

// attention is RoPE on q and k, then attention, over the whole sequence:
// q, k, v (T, Heads, Dh) to (T, Hidden).
func (d *DiT) attention(g *ditGraphs, q, k, v *autograd.Value) *autograd.Value {
	c := d.Config
	t, dh := q.Shape[0], c.headDim()
	q, k = autograd.Rope(q, g.cos, g.sin), autograd.Rope(k, g.cos, g.sin)
	// (T, H, Dh) -> (1, H, T, Dh)
	heads := func(x *autograd.Value) *autograd.Value {
		return autograd.Permute(autograd.Reshape(x, 1, t, c.Heads, dh), 0, 2, 1, 3)
	}
	o := autograd.FusedAttention(heads(q), heads(k), heads(v), float32(1/math.Sqrt(float64(dh))))
	return autograd.Reshape(autograd.Permute(o, 0, 2, 1, 3), t, c.Hidden)
}

// doubleBlock builds a DoubleStreamBlock: the text and image streams each
// have their own weights, and attend jointly (text first).
func (d *DiT) doubleBlock(g *ditGraphs, img, txt, svec *autograd.Value) (imgOut, txtOut *autograd.Value) {
	w := func(suffix string) *autograd.Value { return d.weight(d.double, "double_blocks.0.", suffix) }
	linear := func(x *autograd.Value, p string) *autograd.Value { return d.linear(d.double, "double_blocks.0.", p, x) }
	type stream struct {
		q, k, v *autograd.Value
		mod     []*autograd.Value // shift, scale, gate for attention, then for the MLP
	}
	prepare := func(p string, x *autograd.Value) stream {
		mod := d.chunks(linear(svec, p+"_mod.lin"), 6)
		qkv := linear(d.modulate(x, mod[0], mod[1]), p+"_attn.qkv")
		q, k, v := d.qkv(qkv, w(p+"_attn.norm.query_norm.scale"), w(p+"_attn.norm.key_norm.scale"))
		return stream{q, k, v, mod}
	}
	ts, is := prepare("txt", txt), prepare("img", img)
	attn := d.attention(g,
		autograd.Concat(0, ts.q, is.q),
		autograd.Concat(0, ts.k, is.k),
		autograd.Concat(0, ts.v, is.v))
	finish := func(p string, x, a *autograd.Value, mod []*autograd.Value) *autograd.Value {
		x = autograd.Add(x, autograd.Mul(linear(a, p+"_attn.proj"), mod[2]))
		h := d.modulate(x, mod[3], mod[4])
		m := linear(autograd.Activate(act.GELUTanh, linear(h, p+"_mlp.0")), p+"_mlp.2")
		return autograd.Add(x, autograd.Mul(m, mod[5]))
	}
	tt, ti := txt.Shape[0], img.Shape[0]
	imgOut = finish("img", img, autograd.Slice(attn, 0, tt, ti), is.mod)
	txtOut = finish("txt", txt, autograd.Slice(attn, 0, 0, tt), ts.mod)
	return imgOut, txtOut
}

// singleBlock builds a SingleStreamBlock over the joint sequence x, whose
// attention and MLP run in parallel from one fused input projection.
func (d *DiT) singleBlock(g *ditGraphs, x, svec *autograd.Value) *autograd.Value {
	c := d.Config
	w := func(suffix string) *autograd.Value { return d.weight(d.single, "single_blocks.0.", suffix) }
	linear := func(x *autograd.Value, p string) *autograd.Value { return d.linear(d.single, "single_blocks.0.", p, x) }
	mod := d.chunks(linear(svec, "modulation.lin"), 3)
	l1 := linear(d.modulate(x, mod[0], mod[1]), "linear1")
	parts := autograd.Split(l1, 1, 3*c.Hidden, c.MLPHidden)
	q, k, v := d.qkv(parts[0], w("norm.query_norm.scale"), w("norm.key_norm.scale"))
	attn := d.attention(g, q, k, v)
	m := autograd.Activate(act.GELUTanh, parts[1])
	out := linear(autograd.Concat(1, attn, m), "linear2")
	return autograd.Add(x, autograd.Mul(out, mod[2]))
}

// Forward runs the transformer once, predicting the flow (velocity) for a
// noisy latent:
//   - img: the latent packed into tokens (see Pack), (h*w, PatchFeatures),
//     where (h, w) is the token grid
//   - txt: T5-XXL's output, (T, ContextIn)
//   - y: CLIP-L's pooled output, (VecIn)
//   - timestep: the noise level sigma, in [0, 1]
//   - guidance: the distilled guidance scale (ignored if the model has
//     none)
//
// The result has img's shape.
func (d *DiT) Forward(img *array.AF32, h, w int, txt, y *array.AF32, timestep, guidance float32) (*array.AF32, error) {
	c := d.Config
	ti, tt := h*w, txt.Shape[0]
	if err := array.CheckShape("img", img, ti, c.PatchFeatures()); err != nil {
		return nil, err
	}
	if len(txt.Shape) != 2 || txt.Shape[1] != c.ContextIn {
		return nil, fmt.Errorf("txt has shape %v, want (T, %d)", txt.Shape, c.ContextIn)
	}
	if err := array.CheckShape("y", y, c.VecIn); err != nil {
		return nil, err
	}
	g := d.graphsFor(ti, tt)
	acc := d.acc
	cos, sin := ropeTables(c, tt, h, w)
	for _, in := range []struct {
		v *autograd.Value
		a *array.AF32
	}{
		{g.img, img},
		{g.txt, txt},
		{g.temb, &array.AF32{V: timestepEmbedding(timestep), Shape: []int{1, timestepDim}}},
		{g.gemb, &array.AF32{V: timestepEmbedding(guidance), Shape: []int{1, timestepDim}}},
		{g.y, &array.AF32{V: y.V, Shape: []int{1, c.VecIn}}},
		{g.cos, cos},
		{g.sin, sin},
	} {
		if err := in.v.Set(acc, in.a); err != nil {
			return nil, err
		}
	}

	if err := d.inf.Infer([]*autograd.Value{g.imgH, g.txtH, g.vec, g.svec}); err != nil {
		return nil, fmt.Errorf("embedders: %w", err)
	}
	if err := d.trace("img_in", g.imgH, "txt_in", g.txtH, "vec", g.vec); err != nil {
		return nil, err
	}

	// Copy the embeddings into the blocks' inputs, which must be allocated
	// first.
	for _, v := range []*autograd.Value{g.dImg, g.dTxt, g.dSvec, g.sX, g.sSvec, g.fX, g.fSvec} {
		if v.Y == nil {
			if err := v.Set(acc, array.MakeAF32(v.Shape...)); err != nil {
				return nil, err
			}
		}
	}
	copies := func(pairs ...*autograd.Value) error {
		for i := 0; i < len(pairs); i += 2 {
			if err := acc.Copy(pairs[i].Y, pairs[i+1].Y); err != nil {
				return err
			}
		}
		return nil
	}
	if err := copies(g.dImg, g.imgH, g.dTxt, g.txtH, g.dSvec, g.svec, g.sSvec, g.svec, g.fSvec, g.svec); err != nil {
		return nil, err
	}

	for i := range c.Depth {
		if err := d.loadBlock(d.double, fmt.Sprintf("double_blocks.%d.", i)); err != nil {
			return nil, err
		}
		if err := d.inf.Infer([]*autograd.Value{g.dImgOut, g.dTxtOut}); err != nil {
			return nil, fmt.Errorf("double block %d: %w", i, err)
		}
		if err := copies(g.dImg, g.dImgOut, g.dTxt, g.dTxtOut); err != nil {
			return nil, err
		}
		if err := d.trace(fmt.Sprintf("double.%d.img", i), g.dImg, fmt.Sprintf("double.%d.txt", i), g.dTxt); err != nil {
			return nil, err
		}
	}

	// The single blocks run on the text and image tokens together.
	if err := acc.SliceInto(g.dTxt.Y, g.sX.Y, 0, 0, false); err != nil {
		return nil, err
	}
	if err := acc.SliceInto(g.dImg.Y, g.sX.Y, 0, tt, false); err != nil {
		return nil, err
	}
	for i := range c.DepthSingle {
		if err := d.loadBlock(d.single, fmt.Sprintf("single_blocks.%d.", i)); err != nil {
			return nil, err
		}
		if err := d.inf.Infer([]*autograd.Value{g.sXOut}); err != nil {
			return nil, fmt.Errorf("single block %d: %w", i, err)
		}
		if err := copies(g.sX, g.sXOut); err != nil {
			return nil, err
		}
		if err := d.trace(fmt.Sprintf("single.%d", i), g.sX); err != nil {
			return nil, err
		}
	}

	if err := copies(g.fX, g.sX); err != nil {
		return nil, err
	}
	if err := d.inf.Infer([]*autograd.Value{g.fOut}); err != nil {
		return nil, fmt.Errorf("final layer: %w", err)
	}
	if err := d.trace("final", g.fOut); err != nil {
		return nil, err
	}
	out := array.MakeAF32(ti, c.PatchFeatures())
	if err := g.fOut.Get(out); err != nil {
		return nil, err
	}
	d.keep = true
	return out, nil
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
