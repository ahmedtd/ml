// Package qwen35 runs the text model of Qwen3.5 (such as Qwen/Qwen3.5-9B) as
// a text encoder, as MOSS-Image uses it: it returns the hidden states after
// the last layer and the final norm, for each token. It follows HF
// transformers' modeling_qwen3_5.py.
//
// Qwen3.5 mixes two kinds of layers. Most are Gated DeltaNet linear
// attention, which keeps a state for each head that each token updates; every
// fourth is full attention with a gate on its output. Only text is
// supported, so the multimodal RoPE is plain RoPE.
//
// The layers' weights are streamed from the memory-mapped checkpoint, as
// stream.Weights does for diffusion models: Qwen3.5-9B's are 13.8 GB.
package qwen35

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"

	"github.com/ahmedtd/ml/models/internal/stream"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/matmul"
)

// Config is the shape of a Qwen3.5 text model.
type Config struct {
	VocabSize int
	Width     int
	FF        int // hidden size of the gated feed-forward layers
	Eps       float32

	// Full says which layers are full attention; the others are linear
	// attention. Its length is the number of layers.
	Full []bool

	// Full attention.
	Heads     int // query heads
	KVHeads   int // key and value heads, each shared by Heads/KVHeads query heads
	HeadDim   int
	RotaryDim int     // features of each head that RoPE rotates, the first ones
	Theta     float64 // RoPE base

	// Linear attention.
	LinearKeyHeads   int // each shared by LinearValueHeads/LinearKeyHeads value heads
	LinearValueHeads int
	LinearKeyDim     int
	LinearValueDim   int
	ConvKernel       int // the causal convolution's width
}

// Qwen3_5_9B is the text model of Qwen/Qwen3.5-9B, which is MOSS-Image's text
// encoder.
var Qwen3_5_9B = Config{
	VocabSize: 248320,
	Width:     4096,
	FF:        12288,
	Eps:       1e-6,
	Full:      everyFourth(32),

	Heads:     16,
	KVHeads:   4,
	HeadDim:   256,
	RotaryDim: 64,
	Theta:     1e7,

	LinearKeyHeads:   16,
	LinearValueHeads: 32,
	LinearKeyDim:     128,
	LinearValueDim:   128,
	ConvKernel:       4,
}

func everyFourth(n int) []bool {
	full := make([]bool, n)
	for i := 3; i < n; i += 4 {
		full[i] = true
	}
	return full
}

// Layers returns the number of layers.
func (c Config) Layers() int { return len(c.Full) }

func (c Config) keyDim() int   { return c.LinearKeyHeads * c.LinearKeyDim }
func (c Config) valueDim() int { return c.LinearValueHeads * c.LinearValueDim }
func (c Config) convDim() int  { return 2*c.keyDim() + c.valueDim() }

// Equal reports whether c and o are the same.
func (c Config) Equal(o Config) bool { return reflect.DeepEqual(c, o) }

// LoadConfig reads the text model's configuration from a directory's
// config.json, as Hugging Face has it: Qwen3.5's, with its text_config, or the
// text model's own.
func LoadConfig(dir string) (Config, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Config{}, err
	}
	var f struct {
		ModelType  string          `json:"model_type"`
		TextConfig json.RawMessage `json:"text_config"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return Config{}, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	if f.TextConfig != nil {
		data = f.TextConfig
	}
	var t struct {
		ModelType        string   `json:"model_type"`
		VocabSize        int      `json:"vocab_size"`
		HiddenSize       int      `json:"hidden_size"`
		Intermediate     int      `json:"intermediate_size"`
		Eps              float32  `json:"rms_norm_eps"`
		LayerTypes       []string `json:"layer_types"`
		Heads            int      `json:"num_attention_heads"`
		KVHeads          int      `json:"num_key_value_heads"`
		HeadDim          int      `json:"head_dim"`
		AttnBias         bool     `json:"attention_bias"`
		OutputGate       bool     `json:"attn_output_gate"`
		LinearKeyHeads   int      `json:"linear_num_key_heads"`
		LinearValueHeads int      `json:"linear_num_value_heads"`
		LinearKeyDim     int      `json:"linear_key_head_dim"`
		LinearValueDim   int      `json:"linear_value_head_dim"`
		ConvKernel       int      `json:"linear_conv_kernel_dim"`
		HiddenAct        string   `json:"hidden_act"`
		Rope             struct {
			Type    string  `json:"rope_type"`
			Theta   float64 `json:"rope_theta"`
			Partial float64 `json:"partial_rotary_factor"`
		} `json:"rope_parameters"`
	}
	if err := json.Unmarshal(data, &t); err != nil {
		return Config{}, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	if t.ModelType != "qwen3_5_text" {
		return Config{}, fmt.Errorf("%s/config.json: the model is %q, not Qwen3.5's text model", dir, t.ModelType)
	}
	if t.AttnBias || !t.OutputGate || t.HiddenAct != "silu" || t.Rope.Type != "default" {
		return Config{}, fmt.Errorf("%s/config.json: unsupported attention (bias %v, output gate %v, activation %q, RoPE %q)", dir, t.AttnBias, t.OutputGate, t.HiddenAct, t.Rope.Type)
	}
	c := Config{
		VocabSize: t.VocabSize, Width: t.HiddenSize, FF: t.Intermediate, Eps: t.Eps,
		Heads: t.Heads, KVHeads: t.KVHeads, HeadDim: t.HeadDim,
		RotaryDim: int(float64(t.HeadDim) * t.Rope.Partial), Theta: t.Rope.Theta,
		LinearKeyHeads: t.LinearKeyHeads, LinearValueHeads: t.LinearValueHeads,
		LinearKeyDim: t.LinearKeyDim, LinearValueDim: t.LinearValueDim, ConvKernel: t.ConvKernel,
	}
	for _, lt := range t.LayerTypes {
		switch lt {
		case "full_attention":
			c.Full = append(c.Full, true)
		case "linear_attention":
			c.Full = append(c.Full, false)
		default:
			return Config{}, fmt.Errorf("%s/config.json: unknown layer type %q", dir, lt)
		}
	}
	return c, c.check()
}

func (c Config) check() error {
	switch {
	case c.Layers() == 0:
		return fmt.Errorf("qwen35: no layers")
	case c.KVHeads == 0 || c.Heads%c.KVHeads != 0:
		return fmt.Errorf("qwen35: %d query heads don't share %d key heads evenly", c.Heads, c.KVHeads)
	case c.LinearKeyHeads == 0 || c.LinearValueHeads%c.LinearKeyHeads != 0:
		return fmt.Errorf("qwen35: %d linear value heads don't share %d key heads evenly", c.LinearValueHeads, c.LinearKeyHeads)
	case c.RotaryDim <= 0 || c.RotaryDim%2 != 0 || c.HeadDim%c.RotaryDim != 0:
		return fmt.Errorf("qwen35: RoPE on %d of %d features isn't supported", c.RotaryDim, c.HeadDim)
	case c.ConvKernel < 1:
		return fmt.Errorf("qwen35: a convolution %d wide", c.ConvKernel)
	}
	return nil
}

// Model is a Qwen3.5 text model on an accelerator. Its layers' weights are
// streamed to it from a memory-mapped checkpoint, or kept there if they fit
// (see stream.Weights); the token embeddings are looked up on the host.
type Model struct {
	Config Config

	// Trace, if set, is called with the output of each layer, "layers.N",
	// of each sequence that Encode is given, by its index. It's for tests.
	Trace func(seq int, name string, v *autograd.Value) error

	acc     toolbox.Accelerator
	file    *array.MappedCheckpoint
	weights *stream.Weights
	inf     *autograd.Inferrer

	// The weights of each kind of layer, by suffix, which are loaded with
	// each layer's; and those of the final norm.
	linear, full, final map[string]*autograd.Value
	// first are the prefixes of the first layer of each kind, whose
	// weights the leaves are made from.
	firstLinear, firstFull string

	// Each linear layer's -exp(A_log), (LinearValueHeads), and causal
	// convolution, (ConvKernel, convDim), computed on the host; they're
	// set into negA and conv before it runs.
	negAs, convs []*array.AF32
	negA, conv   *autograd.Value

	ones map[int]*autograd.Value // vectors of ones, for norms' 1 + weight
}

// prefixes are what may be put before the text model's tensors' names. In
// Qwen3.5's checkpoints, it's "model.language_model." (or "language_model."
// in MOSS-Image's), beside the vision model's "model.visual.".
var prefixes = []string{"model.language_model.", "language_model.", "model.", ""}

const embedding = "embed_tokens.weight"

// Load maps the checkpoint at path, a safetensors file or a directory as
// Hugging Face has it (see array.MapCheckpoint), and prepares the model on
// acc. Its weights must be BF16 or F16; the computation is in float32. The
// file stays mapped until Close.
func Load(acc toolbox.Accelerator, path string, cfg Config) (*Model, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	file, err := array.MapCheckpoint(path)
	if err != nil {
		return nil, err
	}
	m := &Model{
		Config:  cfg,
		acc:     acc,
		file:    file,
		weights: stream.New(acc, file),
		inf:     autograd.NewInferrer(acc),
		linear:  map[string]*autograd.Value{},
		full:    map[string]*autograd.Value{},
		final:   map[string]*autograd.Value{},
		ones:    map[int]*autograd.Value{},
	}
	if err := m.init(); err != nil {
		m.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}

// suffixes are the names of the tensors of each kind of layer that are
// streamed, with their shapes.
func (c Config) suffixes(full bool) map[string][]int {
	s := map[string][]int{
		"input_layernorm.weight":          {c.Width},
		"post_attention_layernorm.weight": {c.Width},
		"mlp.gate_proj.weight":            {c.FF, c.Width},
		"mlp.up_proj.weight":              {c.FF, c.Width},
		"mlp.down_proj.weight":            {c.Width, c.FF},
	}
	if full {
		for name, shape := range map[string][]int{
			"self_attn.q_proj.weight": {2 * c.Heads * c.HeadDim, c.Width},
			"self_attn.k_proj.weight": {c.KVHeads * c.HeadDim, c.Width},
			"self_attn.v_proj.weight": {c.KVHeads * c.HeadDim, c.Width},
			"self_attn.o_proj.weight": {c.Width, c.Heads * c.HeadDim},
			"self_attn.q_norm.weight": {c.HeadDim},
			"self_attn.k_norm.weight": {c.HeadDim},
		} {
			s[name] = shape
		}
		return s
	}
	for name, shape := range map[string][]int{
		"linear_attn.in_proj_qkv.weight": {c.convDim(), c.Width},
		"linear_attn.in_proj_z.weight":   {c.valueDim(), c.Width},
		"linear_attn.in_proj_a.weight":   {c.LinearValueHeads, c.Width},
		"linear_attn.in_proj_b.weight":   {c.LinearValueHeads, c.Width},
		"linear_attn.out_proj.weight":    {c.Width, c.valueDim()},
		"linear_attn.norm.weight":        {c.LinearValueDim},
		"linear_attn.dt_bias":            {c.LinearValueHeads},
	} {
		s[name] = shape
	}
	return s
}

func (m *Model) init() error {
	c := m.Config
	if !m.weights.FindPrefix("layers.0.input_layernorm.weight", prefixes...) {
		return fmt.Errorf("not a Qwen3.5 text model: no tensor layers.0.input_layernorm.weight")
	}
	if err := m.weights.CheckFormats(); err != nil {
		return err
	}
	checkShape := func(name string, shape ...int) error {
		info, ok := m.weights.Info(name)
		switch {
		case !ok:
			return fmt.Errorf("no tensor %s", name)
		case !slices.Equal(info.Shape, shape):
			return fmt.Errorf("%s has shape %v, want %v", name, info.Shape, shape)
		case len(shape) == 2 && info.DType != "BF16" && info.DType != "F16":
			return fmt.Errorf("%s is %s; only BF16 and F16 are supported", name, info.DType)
		}
		return nil
	}
	if err := checkShape(embedding, c.VocabSize, c.Width); err != nil {
		return err
	}
	if err := checkShape("norm.weight", c.Width); err != nil {
		return err
	}
	if _, ok := m.weights.Info(fmt.Sprintf("layers.%d.input_layernorm.weight", c.Layers())); ok {
		return fmt.Errorf("the checkpoint has more than the %d layers configured", c.Layers())
	}
	for i, full := range c.Full {
		p := fmt.Sprintf("layers.%d.", i)
		for suffix, shape := range c.suffixes(full) {
			if err := checkShape(p+suffix, shape...); err != nil {
				return err
			}
		}
		if full {
			if m.firstFull == "" {
				m.firstFull = p
			}
			continue
		}
		if m.firstLinear == "" {
			m.firstLinear = p
		}
		if err := checkShape(p+"linear_attn.A_log", c.LinearValueHeads); err != nil {
			return err
		}
		if err := checkShape(p+"linear_attn.conv1d.weight", c.convDim(), 1, c.ConvKernel); err != nil {
			return err
		}
		a, err := m.weights.ReadAF32(p + "linear_attn.A_log")
		if err != nil {
			return err
		}
		for j, x := range a.V {
			a.V[j] = -float32(math.Exp(float64(x)))
		}
		w, err := m.weights.ReadAF32(p + "linear_attn.conv1d.weight")
		if err != nil {
			return err
		}
		// (convDim, 1, K) to (K, convDim).
		conv := array.MakeAF32(c.ConvKernel, c.convDim())
		for ch := range c.convDim() {
			for j := range c.ConvKernel {
				conv.V[j*c.convDim()+ch] = w.V[ch*c.ConvKernel+j]
			}
		}
		m.negAs, m.convs = append(m.negAs, a), append(m.convs, conv)
	}
	m.negA = input(c.LinearValueHeads)
	m.conv = input(c.ConvKernel, c.convDim())
	return nil
}

func input(shape ...int) *autograd.Value { return autograd.Concrete(array.MakeAF32(shape...)) }

// Close releases the accelerator memory and unmaps the checkpoint.
func (m *Model) Close() {
	if m.file == nil {
		return
	}
	m.weights.Reset()
	var vs []*autograd.Value
	for _, leaves := range []map[string]*autograd.Value{m.linear, m.full, m.final} {
		for _, v := range leaves {
			vs = append(vs, v)
		}
	}
	for _, v := range m.ones {
		vs = append(vs, v)
	}
	if m.negA != nil {
		vs = append(vs, m.negA, m.conv)
	}
	autograd.Release(vs...)
	m.inf.Close()
	m.weights.Close() // and the file
	m.file = nil
}

// graphs are one sequence's graphs: of a linear and a full attention layer,
// and of the final norm. Each runs on x and leaves the result in out.
type graphs struct {
	n                   int
	linear, full, final layerGraph
}

func (g *graphs) roots() []*autograd.Value {
	return []*autograd.Value{g.linear.out, g.full.out, g.final.out}
}

// release frees what the graphs hold on the accelerator, but not the weights
// and other values that they share with other graphs.
func (m *Model) release(gs []*graphs) {
	shared := map[*autograd.Value]bool{m.negA: true, m.conv: true}
	for _, leaves := range []map[string]*autograd.Value{m.linear, m.full, m.final} {
		for _, v := range leaves {
			shared[v] = true
		}
	}
	for _, v := range m.ones {
		shared[v] = true
	}
	var roots []*autograd.Value
	for _, g := range gs {
		roots = append(roots, g.roots()...)
	}
	for _, v := range autograd.TopologicalSort(roots) {
		if !shared[v] {
			autograd.Release(v)
		}
	}
}

type layerGraph struct{ x, out *autograd.Value }

func (m *Model) ones1(n int) *autograd.Value {
	v, ok := m.ones[n]
	if !ok {
		a := array.MakeAF32(n)
		for i := range a.V {
			a.V[i] = 1
		}
		v = autograd.Concrete(a)
		m.ones[n] = v
	}
	return v
}

// norm1p is Qwen3.5's RMSNorm, whose weight w is stored as its difference
// from 1.
func (m *Model) norm1p(x, w *autograd.Value) *autograd.Value {
	n := w.Shape[0]
	return autograd.Mul(autograd.Normalize(x, m.Config.Eps, false), autograd.Add(w, m.ones1(n)))
}

func (m *Model) build(n int) *graphs {
	g := &graphs{n: n}
	g.linear = m.buildLinear(n)
	g.full = m.buildFull(n)
	x := input(n, m.Config.Width)
	g.final = layerGraph{x, m.norm1p(x, m.weights.Leaf(m.final, "", "norm.weight"))}
	return g
}

func (m *Model) mlp(x *autograd.Value, leaf func(string) *autograd.Value) *autograd.Value {
	h := m.norm1p(x, leaf("post_attention_layernorm.weight"))
	gated := autograd.Mul(autograd.Activate(act.SiLU, autograd.Linear(h, leaf("mlp.gate_proj.weight"), nil)), autograd.Linear(h, leaf("mlp.up_proj.weight"), nil))
	return autograd.Add(x, autograd.Linear(gated, leaf("mlp.down_proj.weight"), nil))
}

// buildLinear builds a Gated DeltaNet layer over n tokens.
func (m *Model) buildLinear(n int) layerGraph {
	c := m.Config
	leaf := func(suffix string) *autograd.Value { return m.weights.Leaf(m.linear, m.firstLinear, suffix) }
	linear := func(x *autograd.Value, name string) *autograd.Value {
		return autograd.Linear(x, leaf("linear_attn."+name+".weight"), nil)
	}
	x := input(n, c.Width)
	h := m.norm1p(x, leaf("input_layernorm.weight"))

	// The causal depthwise convolution over the queries, keys and values,
	// as a sum of shifted copies, each times one column of the kernel.
	qkv := linear(h, "in_proj_qkv")
	K, dim := c.ConvKernel, c.convDim()
	padded := qkv
	if K > 1 {
		padded = autograd.Concat(0, input(K-1, dim), qkv)
	}
	var conv *autograd.Value
	for j := range K {
		term := autograd.Mul(autograd.Slice(padded, 0, j, n), autograd.Reshape(autograd.Slice(m.conv, 0, j, 1), dim))
		if conv == nil {
			conv = term
		} else {
			conv = autograd.Add(conv, term)
		}
	}
	parts := autograd.Split(autograd.Activate(act.SiLU, conv), 1, c.keyDim(), c.keyDim(), c.valueDim())

	// The queries and keys are scaled to unit length (HF's l2norm, eps
	// 1e-6), as an RMSNorm with a constant weight; the queries are also
	// scaled by 1/sqrt(Dk).
	dk := c.LinearKeyDim
	constant := func(v float32) *autograd.Value {
		a := array.MakeAF32(dk)
		for i := range a.V {
			a.V[i] = v
		}
		return autograd.Concrete(a)
	}
	l2 := func(x *autograd.Value, scale float32) *autograd.Value {
		return autograd.RMSNorm(autograd.Reshape(x, n, c.LinearKeyHeads, dk), constant(scale), 1e-6/float32(dk))
	}
	q := l2(parts[0], 1/float32(dk))
	k := l2(parts[1], float32(1/math.Sqrt(float64(dk))))
	v := autograd.Reshape(parts[2], n, c.LinearValueHeads, c.LinearValueDim)

	beta := autograd.Activate(act.Sigmoid, linear(h, "in_proj_b"))
	g := autograd.Mul(autograd.Activate(act.Softplus, autograd.Add(linear(h, "in_proj_a"), leaf("linear_attn.dt_bias"))), m.negA)
	o := autograd.GatedDeltaRule(q, k, v, g, beta)

	// The gated norm, over each head.
	z := autograd.Reshape(linear(h, "in_proj_z"), n, c.LinearValueHeads, c.LinearValueDim)
	o = autograd.Mul(autograd.RMSNorm(o, leaf("linear_attn.norm.weight"), c.Eps), autograd.Activate(act.SiLU, z))
	x1 := autograd.Add(x, linear(autograd.Reshape(o, n, c.valueDim()), "out_proj"))
	return layerGraph{x, m.mlp(x1, leaf)}
}

// buildFull builds a full attention layer over n tokens.
//
// Its RoPE rotates features j and j + RotaryDim/2 of each head together, for
// j < RotaryDim/2, while Rope rotates adjacent features. So the queries and
// keys are permuted to put those pairs together before Rope. Attention only
// uses their dot products, which the order doesn't change, so they're not
// permuted back.
//
// Grouped-query attention stacks the query heads that share a key head, as in
// package qwen3: query t*G+j is token t's query head (key head)*G+j.
func (m *Model) buildFull(n int) layerGraph {
	c := m.Config
	leaf := func(suffix string) *autograd.Value { return m.weights.Leaf(m.full, m.firstFull, suffix) }
	linear := func(x *autograd.Value, name string) *autograd.Value {
		return autograd.Linear(x, leaf("self_attn."+name+".weight"), nil)
	}
	G, dh, r := c.Heads/c.KVHeads, c.HeadDim, c.RotaryDim
	cos, sin := ropeTables(c, n)
	mask := causalMask(G, n)

	x := input(n, c.Width)
	h := m.norm1p(x, leaf("input_layernorm.weight"))
	qg := autograd.Split(autograd.Reshape(linear(h, "q_proj"), n, c.Heads, 2*dh), 2, dh, dh)
	rope := func(x, norm *autograd.Value, heads int) *autograd.Value {
		x = m.norm1p(x, norm)
		x = autograd.Permute(autograd.Reshape(x, n, heads, dh/r, 2, r/2), 0, 1, 2, 4, 3)
		return autograd.Rope(autograd.Reshape(x, n, heads, dh), cos, sin)
	}
	q := rope(qg[0], leaf("self_attn.q_norm.weight"), c.Heads)
	k := rope(autograd.Reshape(linear(h, "k_proj"), n, c.KVHeads, dh), leaf("self_attn.k_norm.weight"), c.KVHeads)
	v := autograd.Reshape(linear(h, "v_proj"), n, c.KVHeads, dh)

	// (n, KVHeads, dh) to (1, KVHeads, n, dh), and the queries stacked.
	byHead := func(x *autograd.Value) *autograd.Value {
		return autograd.Permute(autograd.Reshape(x, 1, n, c.KVHeads, dh), 0, 2, 1, 3)
	}
	q = autograd.Reshape(autograd.Permute(autograd.Reshape(q, 1, n, c.KVHeads, G, dh), 0, 2, 1, 3, 4), 1, c.KVHeads, n*G, dh)
	scores := autograd.MatMul(q, byHead(k), matmul.Params{TransB: true, Scale: float32(1 / math.Sqrt(float64(dh)))})
	a := autograd.MatMul(autograd.Softmax(autograd.Add(scores, mask)), byHead(v), matmul.Params{})
	a = autograd.Permute(autograd.Reshape(a, 1, c.KVHeads, n, G, dh), 0, 2, 1, 3, 4)
	a = autograd.Mul(autograd.Reshape(a, n, c.Heads*dh), autograd.Activate(act.Sigmoid, autograd.Reshape(qg[1], n, c.Heads*dh)))
	return layerGraph{x, m.mlp(autograd.Add(x, linear(a, "o_proj")), leaf)}
}

// ropeTables returns the rotations of positions 0 to n-1, (n, HeadDim/2), for
// the features as buildFull permutes them: pair p is feature pair p of the
// first RotaryDim, rotated by p * theta^(-2p/RotaryDim), and the pairs after
// them aren't rotated. The angles are rounded to float32 at each step, as
// PyTorch computes them.
func ropeTables(c Config, n int) (cos, sin *autograd.Value) {
	half, rhalf := c.HeadDim/2, c.RotaryDim/2
	ct, st := array.MakeAF32(n, half), array.MakeAF32(n, half)
	for t := range n {
		for p := range half {
			if p >= rhalf {
				ct.V[t*half+p] = 1
				continue
			}
			freq := 1 / float32(math.Pow(c.Theta, float64(float32(2*p)/float32(c.RotaryDim))))
			a := float64(freq * float32(t))
			ct.V[t*half+p], st.V[t*half+p] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	return autograd.Concrete(ct), autograd.Concrete(st)
}

// causalMask returns the attention mask of n tokens' stacked queries, (G*n,
// n): query t*G+j sees the keys up to token t.
func causalMask(G, n int) *autograd.Value {
	mask := array.MakeAF32(G*n, n)
	for t := range n {
		for j := range G {
			row := mask.V[(t*G+j)*n:][:n]
			for k := t + 1; k < n; k++ {
				row[k] = autograd.MaskedScore
			}
		}
	}
	return autograd.Concrete(mask)
}

// Encode returns the hidden states after the last layer and the final norm
// of each sequence of tokens, (len(tokens), Width), as HF's
// last_hidden_state. Each token attends only to itself and those before it.
// The sequences run through each layer in turn, so that its weights are
// loaded once for all of them.
func (m *Model) Encode(seqs ...[]int) ([]*array.AF32, error) {
	if m.file == nil {
		return nil, fmt.Errorf("qwen35: the model is closed")
	}
	if len(seqs) == 0 {
		return nil, nil
	}
	m.weights.Reset() // the new graphs need room
	var gs []*graphs
	defer func() { m.release(gs) }()
	for _, tokens := range seqs {
		if len(tokens) == 0 {
			return nil, fmt.Errorf("qwen35: no tokens")
		}
		gs = append(gs, m.build(len(tokens)))
	}

	// The first layer's input, and each layer's after it, are allocated
	// before anything runs, since they're copied into.
	for i, g := range gs {
		x, err := m.embed(seqs[i])
		if err != nil {
			return nil, err
		}
		first := g.linear.x
		if m.Config.Full[0] {
			first = g.full.x
		}
		if err := first.Set(m.acc, x); err != nil {
			return nil, err
		}
		for _, v := range []*autograd.Value{g.linear.x, g.full.x, g.final.x} {
			if v.Y == nil {
				if err := v.Set(m.acc, array.MakeAF32(v.Shape...)); err != nil {
					return nil, err
				}
			}
		}
	}

	linear := 0 // linear layers run so far
	for i, full := range m.Config.Full {
		leaves, name := m.linear, fmt.Sprintf("layers.%d", i)
		if full {
			leaves = m.full
		} else {
			if err := m.negA.Set(m.acc, m.negAs[linear]); err != nil {
				return nil, err
			}
			if err := m.conv.Set(m.acc, m.convs[linear]); err != nil {
				return nil, err
			}
			linear++
		}
		if err := m.weights.LoadBlock(leaves, name+"."); err != nil {
			return nil, err
		}
		for s, g := range gs {
			l, next := g.linear, g.final
			if full {
				l = g.full
			}
			if i+1 < len(m.Config.Full) {
				next = g.linear
				if m.Config.Full[i+1] {
					next = g.full
				}
			}
			if err := m.inf.Infer([]*autograd.Value{l.out}); err != nil {
				return nil, fmt.Errorf("%s: %w", name, err)
			}
			if m.Trace != nil {
				if err := m.Trace(s, name, l.out); err != nil {
					return nil, err
				}
			}
			if err := m.acc.Copy(next.x.Y, l.out.Y); err != nil {
				return nil, err
			}
		}
	}
	m.weights.PassDone()

	var outs []*array.AF32
	for _, g := range gs {
		if err := m.inf.Infer([]*autograd.Value{g.final.out}); err != nil {
			return nil, fmt.Errorf("final norm: %w", err)
		}
		out := array.MakeAF32(g.final.out.Shape...)
		if err := g.final.out.Get(out); err != nil {
			return nil, err
		}
		outs = append(outs, out)
	}
	return outs, nil
}

// embed looks up the tokens' embeddings, (len(tokens), Width).
func (m *Model) embed(tokens []int) (*array.AF32, error) {
	name := ""
	for _, p := range prefixes {
		if _, ok := m.file.Tensors[p+embedding]; ok {
			name = p + embedding
			break
		}
	}
	bits, dtype, err := m.file.View16(name)
	if err != nil {
		return nil, err
	}
	convert := array.F16ToF32
	if dtype == "BF16" {
		convert = array.BF16ToF32
	}
	w := m.Config.Width
	x := array.MakeAF32(len(tokens), w)
	for i, id := range tokens {
		if id < 0 || id >= m.Config.VocabSize {
			return nil, fmt.Errorf("qwen35: token %d is not in the vocabulary", id)
		}
		convert(x.V[i*w:(i+1)*w], bits[id*w:(id+1)*w])
	}
	return x, nil
}
