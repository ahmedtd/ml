package flux

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ahmedtd/ml/models/clip"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// LoRA is a low-rank adaptation of Flux: for some of its linear layers, a
// change to the weight that's the product of two thin matrices,
//
//	W' = W + strength * alpha/rank * up * down
//
// It can change the DiT, and CLIP-L too. See DiT.SetLoRAs and
// LoadTextEncoders.
type LoRA struct {
	// Strength scales the change. ComfyUI's LoRA nodes call it
	// strength_model and strength_clip.
	Strength float32

	path string
	dit  map[string][]loraPart // by layer, such as double_blocks.0.img_attn.qkv
	clip map[string][]loraPart // by layer, such as text_model.encoder.layers.0.mlp.fc1
}

// loraPart is a change to some rows of a layer's weight (Out, In).
type loraPart struct {
	down *array.AF32 // (rank, In)
	up   *array.AF32 // (rows, rank)
	loraTarget
	scale float32 // alpha/rank
}

// loraTarget is what part of which layer a LoRA's matrices are for.
type loraTarget struct {
	layer       string
	start, rows int  // which rows of the weight; all of them if rows is 0
	swap        bool // whether the first and second half of the rows are swapped
	clip        bool // whether it's a CLIP-L layer, rather than the DiT's
}

// loraSuffixes are the endings of the names of a layer's up and down
// matrices, in the formats that ComfyUI's LoRAAdapter loads.
var loraSuffixes = [][2]string{
	{".lora_up.weight", ".lora_down.weight"}, // kohya
	{".lora_B.weight", ".lora_A.weight"},     // PEFT
	{".lora_B.default.weight", ".lora_A.default.weight"},
	{".lora.up.weight", ".lora.down.weight"},
	{"_lora.up.weight", "_lora.down.weight"},
	{".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"},
	{".lora_B", ".lora_A"},
}

// loraTargets returns the layers a LoRA can change, by the names that
// training programs give them: those that ComfyUI knows, from
// model_lora_keys_unet, flux_to_diffusers and model_lora_keys_clip.
func loraTargets(c DiTConfig) map[string]loraTarget {
	m := map[string]loraTarget{}
	// native adds a layer by its name in Black Forest Labs' checkpoint.
	native := func(layer string) {
		t := loraTarget{layer: layer}
		m["lora_unet_"+strings.ReplaceAll(layer, ".", "_")] = t // kohya
		m["diffusion_model."+layer] = t                         // ai-toolkit and others
	}
	// diffusers adds a layer, or part of one, by its name in the diffusers
	// library.
	diffusers := func(name string, t loraTarget) {
		under := strings.ReplaceAll(name, ".", "_")
		m["transformer."+name] = t
		m["lycoris_"+under] = t          // SimpleTrainer
		m["lora_transformer_"+under] = t // OneTrainer
		m[name] = t                      // DiffSynth
	}
	h := c.Hidden
	for i := range c.Depth {
		from, to := fmt.Sprintf("transformer_blocks.%d.", i), fmt.Sprintf("double_blocks.%d.", i)
		for _, s := range []struct {
			stream, q, k, v, proj, norm, ff string
		}{
			{"img", "to_q", "to_k", "to_v", "to_out.0", "norm1", "ff"},
			{"txt", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "norm1_context", "ff_context"},
		} {
			p := to + s.stream
			for _, l := range []string{"_attn.qkv", "_attn.proj", "_mlp.0", "_mlp.2", "_mod.lin"} {
				native(p + l)
			}
			for j, n := range []string{s.q, s.k, s.v} {
				diffusers(from+"attn."+n, loraTarget{layer: p + "_attn.qkv", start: j * h, rows: h})
			}
			diffusers(from+"attn."+s.proj, loraTarget{layer: p + "_attn.proj"})
			diffusers(from+s.norm+".linear", loraTarget{layer: p + "_mod.lin"})
			for _, n := range []string{".net.0.proj", ".linear_in"} {
				diffusers(from+s.ff+n, loraTarget{layer: p + "_mlp.0"})
			}
			for _, n := range []string{".net.2", ".linear_out"} {
				diffusers(from+s.ff+n, loraTarget{layer: p + "_mlp.2"})
			}
		}
	}
	for i := range c.DepthSingle {
		from, to := fmt.Sprintf("single_transformer_blocks.%d.", i), fmt.Sprintf("single_blocks.%d.", i)
		for _, l := range []string{"linear1", "linear2", "modulation.lin"} {
			native(to + l)
		}
		m["diffusion_model."+to+"linear1_qkv"] = loraTarget{layer: to + "linear1", rows: 3 * h}
		for j, n := range []string{"to_q", "to_k", "to_v"} {
			diffusers(from+"attn."+n, loraTarget{layer: to + "linear1", start: j * h, rows: h})
		}
		diffusers(from+"proj_mlp", loraTarget{layer: to + "linear1", start: 3 * h, rows: c.MLPHidden})
		diffusers(from+"proj_out", loraTarget{layer: to + "linear2"})
		diffusers(from+"norm.linear", loraTarget{layer: to + "modulation.lin"})
	}
	basic := map[string]string{
		"img_in":               "x_embedder",
		"txt_in":               "context_embedder",
		"time_in.in_layer":     "time_text_embed.timestep_embedder.linear_1",
		"time_in.out_layer":    "time_text_embed.timestep_embedder.linear_2",
		"vector_in.in_layer":   "time_text_embed.text_embedder.linear_1",
		"vector_in.out_layer":  "time_text_embed.text_embedder.linear_2",
		"final_layer.linear":   "proj_out",
		finalModulation:        "norm_out.linear",
		"guidance_in.in_layer": "time_text_embed.guidance_embedder.linear_1", "guidance_in.out_layer": "time_text_embed.guidance_embedder.linear_2",
	}
	for layer, name := range basic {
		if !c.Guidance && strings.HasPrefix(layer, "guidance_in.") {
			continue
		}
		native(layer)
		// diffusers has the final layer's scale before its shift.
		diffusers(name, loraTarget{layer: layer, swap: layer == finalModulation})
	}

	for i := range clip.CLIPL.Layers {
		for _, l := range []string{"mlp.fc1", "mlp.fc2", "self_attn.k_proj", "self_attn.q_proj", "self_attn.v_proj", "self_attn.out_proj"} {
			layer := fmt.Sprintf("text_model.encoder.layers.%d.%s", i, l)
			t := loraTarget{layer: layer, clip: true}
			under := strings.ReplaceAll(layer, ".", "_")
			m["lora_te_"+under] = t
			m["lora_te1_"+under] = t
			m["text_encoder."+layer] = t
			m["text_encoders.clip_l.transformer."+layer] = t
		}
	}
	return m
}

// finalModulation is the final layer's modulation.
const finalModulation = "final_layer.adaLN_modulation.1"

// LoadLoRA reads a LoRA for a Flux model with the given configuration. It
// accepts the names used by the common training programs; see loraTargets.
//
// If any of the file's tensors can't be applied, that's an error, since the
// images would be wrong. (ComfyUI only logs a warning.) Not supported:
// changes to T5 or to biases and norms, and variations on LoRA such as DoRA,
// LoHa and LoKr.
func LoadLoRA(path string, strength float32, cfg DiTConfig) (*LoRA, error) {
	fh, f, err := openSafeTensors(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	l := &LoRA{Strength: strength, path: path, dit: map[string][]loraPart{}, clip: map[string][]loraPart{}}
	if err := l.read(f, loraTargets(cfg)); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return l, nil
}

func (l *LoRA) read(f *array.SafeTensorsFile, targets map[string]loraTarget) error {
	names := slices.Sorted(maps.Keys(f.Tensors))
	used := map[string]bool{}
	for _, name := range names {
		for _, s := range loraSuffixes {
			base, ok := strings.CutSuffix(name, s[0])
			if !ok {
				continue
			}
			t, ok := targets[base]
			if !ok {
				break
			}
			p, err := readPart(f, name, base+s[1], base+".alpha", t)
			if err != nil {
				return err
			}
			used[name], used[base+s[1]], used[base+".alpha"] = true, true, true
			if t.clip {
				l.clip[t.layer] = append(l.clip[t.layer], p)
			} else {
				l.dit[t.layer] = append(l.dit[t.layer], p)
			}
			break
		}
	}
	var unused []string
	for _, name := range names {
		// Flux doesn't use CLIP-L's text projection.
		if !used[name] && !strings.HasPrefix(name, "lora_te1_text_projection.") {
			unused = append(unused, name)
		}
	}
	if len(unused) > 0 {
		return fmt.Errorf("%d of the LoRA's %d tensors aren't supported, such as %q", len(unused), len(names), unused[0])
	}
	if len(l.dit)+len(l.clip) == 0 {
		return errors.New("not a LoRA: it has no tensors for Flux's layers")
	}
	return nil
}

func readPart(f *array.SafeTensorsFile, up, down, alpha string, t loraTarget) (loraPart, error) {
	p := loraPart{loraTarget: t, scale: 1}
	var err error
	if p.up, err = f.ReadAF32(up); err != nil {
		return p, err
	}
	if p.down, err = f.ReadAF32(down); err != nil {
		return p, err
	}
	if len(p.up.Shape) != 2 || len(p.down.Shape) != 2 || p.up.Shape[1] != p.down.Shape[0] {
		return p, fmt.Errorf("%s %v and %s %v aren't matrices of the same rank", up, p.up.Shape, down, p.down.Shape)
	}
	if _, ok := f.Tensors[alpha]; ok {
		a, err := f.ReadAF32(alpha)
		if err != nil {
			return p, err
		}
		if len(a.V) != 1 {
			return p, fmt.Errorf("%s has shape %v, want a single value", alpha, a.Shape)
		}
		p.scale = a.V[0] / float32(p.rank())
	}
	return p, nil
}

func (p loraPart) rank() int { return p.down.Shape[0] }

// check returns an error if p doesn't fit a weight (out, in).
func (p loraPart) check(out, in int) error {
	rows := p.rows
	if rows == 0 {
		rows = out
	}
	if p.up.Shape[0] != rows || p.down.Shape[1] != in {
		return fmt.Errorf("the LoRA's change to %s is (%d, %d), want (%d, %d)", p.layer, p.up.Shape[0], p.down.Shape[1], rows, in)
	}
	return nil
}

// row returns the row of the layer's weight that row r of p.up is for.
func (p loraPart) row(r int) int {
	if p.swap {
		n := p.up.Shape[0]
		r = (r + n/2) % n
	}
	return p.start + r
}

// applyCLIP adds the LoRA's change to CLIP-L's weights, before they're
// uploaded.
func (l *LoRA) applyCLIP(m *clip.Model) error {
	for i, layer := range m.Layers {
		for name, w := range map[string]*autograd.Value{
			"self_attn.q_proj": layer.Q.W, "self_attn.k_proj": layer.K.W, "self_attn.v_proj": layer.V.W,
			"self_attn.out_proj": layer.O.W, "mlp.fc1": layer.FC1.W, "mlp.fc2": layer.FC2.W,
		} {
			out, in := w.Shape[0], w.Shape[1]
			for _, p := range l.clip[fmt.Sprintf("text_model.encoder.layers.%d.%s", i, name)] {
				if err := p.check(out, in); err != nil {
					return fmt.Errorf("%s: %w", l.path, err)
				}
				for r := range p.up.Shape[0] {
					dst := w.Init.V[p.row(r)*in:][:in]
					for k := range p.rank() {
						s := l.Strength * p.scale * p.up.V[r*p.rank()+k]
						for j, d := range p.down.V[k*in:][:in] {
							dst[j] += s * d
						}
					}
				}
			}
		}
	}
	return nil
}

// The DiT's weights stay as they are, and its LoRAs are extra layers beside
// them:
//
//	y = x Wᵀ + b + (x downᵀ) upᵀ
//
// Changing W instead, as ComfyUI does, would mean rounding the sum to W's
// format, which for fp8 can lose much of a small change.
//
// All the LoRAs' changes to a layer are put together as one, with the sum of
// their ranks. A single graph runs all the blocks of a kind, so a layer has the
// same rank in each, padded with zeros.

// loraTensor is a down or up matrix, in bfloat16.
type loraTensor struct {
	bits  []uint16
	shape []int
}

const (
	loraDown = ".lora_down"
	loraUp   = ".lora_up" // including the scale and strength
)

// SetLoRAs sets the LoRAs to apply. It must be called before the first Forward.
// It's fine if some only change CLIP-L.
func (d *DiT) SetLoRAs(loras ...*LoRA) error {
	if len(d.graphs) > 0 {
		return errors.New("flux: SetLoRAs called after Forward")
	}
	type scaledPart struct {
		loraPart
		scale float32 // with the strength
	}
	parts := map[string][]scaledPart{} // by layer
	for _, l := range loras {
		if l.Strength == 0 {
			continue
		}
		for layer, ps := range l.dit {
			info, ok := d.file.Tensors[d.prefix+layer+".weight"]
			if !ok || len(info.Shape) != 2 {
				return fmt.Errorf("%s: the model has no layer %s", l.path, layer)
			}
			for _, p := range ps {
				if err := p.check(info.Shape[0], info.Shape[1]); err != nil {
					return fmt.Errorf("%s: %w", l.path, err)
				}
				parts[layer] = append(parts[layer], scaledPart{p, l.Strength * p.scale})
			}
		}
	}

	// The layers that share a graph node, and the rank they need.
	ranks := map[string]int{} // by the layer's name in block 0
	for layer, ps := range parts {
		rank := 0
		for _, p := range ps {
			rank += p.rank()
		}
		first, _ := d.sameLayers(layer)
		ranks[first] = max(ranks[first], rank)
	}
	tensors := map[string]loraTensor{}
	for first, rank := range ranks {
		shape := d.file.Tensors[d.prefix+first+".weight"].Shape
		out, in := shape[0], shape[1]
		zeroDown, zeroUp := make([]uint16, rank*in), make([]uint16, out*rank)
		_, layers := d.sameLayers(first)
		for _, layer := range layers {
			down, up := zeroDown, zeroUp
			if ps := parts[layer]; len(ps) > 0 {
				down, up = make([]uint16, rank*in), make([]uint16, out*rank)
				k0 := 0
				for _, p := range ps {
					array.F32ToBF16(down[k0*in:][:len(p.down.V)], p.down.V)
					n := p.rank()
					row := make([]float32, n)
					for r := range p.up.Shape[0] {
						for k, u := range p.up.V[r*n:][:n] {
							row[k] = p.scale * u
						}
						array.F32ToBF16(up[p.row(r)*rank+k0:][:n], row)
					}
					k0 += n
				}
			}
			tensors[layer+loraDown] = loraTensor{down, []int{rank, in}}
			tensors[layer+loraUp] = loraTensor{up, []int{out, rank}}
		}
	}
	d.loras = tensors
	return nil
}

// sameLayers returns all the layers that run as the same graph node as
// layer: the same one of every block, or just itself if it isn't in a block.
// first is the one in block 0.
func (d *DiT) sameLayers(layer string) (first string, all []string) {
	for _, b := range []struct {
		prefix string
		n      int
	}{{"double_blocks.", d.Config.Depth}, {"single_blocks.", d.Config.DepthSingle}} {
		if rest, ok := strings.CutPrefix(layer, b.prefix); ok {
			_, suffix, _ := strings.Cut(rest, ".")
			for i := range b.n {
				all = append(all, fmt.Sprintf("%s%d.%s", b.prefix, i, suffix))
			}
			return all[0], all
		}
	}
	return layer, []string{layer}
}

// linear applies the linear layer named prefix+name, with its LoRA if it has
// one.
func (d *DiT) linear(leaves map[string]*autograd.Value, prefix, name string, x *autograd.Value) *autograd.Value {
	w := func(suffix string) *autograd.Value { return d.weight(leaves, prefix, name+suffix) }
	y := autograd.Linear(x, w(".weight"), w(".bias"))
	if _, ok := d.loras[prefix+name+loraUp]; ok {
		y = autograd.Add(y, autograd.Linear(autograd.Linear(x, w(loraDown), nil), w(loraUp), nil))
	}
	return y
}
