// Package qwen4 runs Qwen4's text model (such as Qwen/Qwen4-35B-A3B-FP8) to
// predict the next token, keeping the state of the tokens before it. It
// follows transformers' modeling_qwen4_exp.py.
//
// Qwen4 is Qwen3.5's mixture of Gated DeltaNet linear attention and gated
// full attention layers, with these changes:
//
//   - Hyper-connections: the residual is Streams copies of the hidden state
//     (each Width wide), which each layer mixes into its input with weights
//     computed from them, and adds its output back into with others. They
//     take the place of the layer norms.
//   - The full attention layers are QSA (Qwen Sparse Attention): each query
//     attends to the keys in the blocks of keys that an indexer scores
//     highest, and to the latest keys. See qsa.go.
//   - The feed-forward layers are a mixture of experts, with a shared
//     expert. The experts stay in the memory-mapped checkpoint, and those
//     used most recently are cached on the accelerator: see experts.go.
//   - PLE: hashed n-gram embeddings, from a table in the checkpoint, added
//     to the residual before one layer. See ple.go.
//
// Multi-token prediction and vision aren't supported.
package qwen4

import (
	"fmt"
	"github.com/ahmedtd/ml/models/llm"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Options configures a Model.
type Options struct {
	// ExpertCache is how much accelerator memory to keep experts in, in
	// bytes: 4 GiB if 0. It's made big enough for the experts of a layer
	// that one chunk of tokens uses at once.
	ExpertCache int64
	// MaxContext is the most tokens that the context can hold, 32768 if
	// 0. The full attention layers' keys and values take 40 KiB a token
	// for Qwen4-35B-A3B.
	MaxContext int
	// FP32 runs prompts in float32 even on an accelerator with fast bf16
	// matrix hardware, where Append otherwise rounds their products'
	// operands to bf16 (see llm.PromptBF16).
	FP32 bool
}

// Model is Qwen4's text model on an accelerator. The weights other than the
// experts' and the n-gram table are uploaded to it; the token embeddings are
// looked up on the host.
//
// A model holds one context, the tokens given to Append so far. It's safe for
// concurrent use; calls are serialized.
type Model struct {
	Config Config

	// Trace, if set, is called with each layer's output, "layers.N", (n,
	// Streams*Width), and the final mixer's, "out", (n, Width), for each
	// chunk of tokens that Append runs. It's for tests.
	Trace func(name string, v *autograd.Value) error

	mu      sync.Mutex
	acc     toolbox.Accelerator
	file    *array.MappedCheckpoint // nil once closed
	prefix  string
	opts    Options
	layers  []*layer
	mixer   hcWeights       // the final mixer, without injection
	head    *autograd.Value // (VocabSize, Width)
	ple     *pleTable       // nil without PLE
	pleW    pleWeights
	experts *expertCache

	// shared marks the values that graphs share, which releasing a graph
	// mustn't free: the weights, constants and state.
	shared map[*autograd.Value]bool
	zeros  map[int]*autograd.Value    // the linear layers' biases, by size
	consts map[string]*autograd.Value // constant vectors, by value and size
	meanS  *autograd.Value            // (1, Streams) of 1/Streams
	dotW   *autograd.Value            // (1, Width) of 1/sqrt(Width)

	// steps are the graphs for one token, by cache size.
	steps map[int]*graphs

	// The context: its tokens, and how many of them the state holds (-1
	// if the state must be rebuilt, after Truncate).
	tokens []int
	pos    int

	// The state.
	cache   *kvCache
	written int               // positions of the cache that may be nonzero
	slots   *autograd.Value   // cache rows to write one token's keys and values to
	conv    []*autograd.Value // linear layers' convolution inputs, (ConvKernel-1, convDim)
	ssm     []*autograd.Value // linear layers' DeltaNet state, (LinearValueHeads, LinearKeyDim, LinearValueDim)
	pleConv *autograd.Value   // PLE's convolution inputs, (pleHistory, Streams*Width)
	qsa     []*qsaState       // full layers' index keys
}

// hcWeights are a hyper-connection's: they mix the residual streams into a
// layer's input, and weight the layer's output in each stream.
type hcWeights struct {
	norm     *autograd.Value // (Streams, Width), with 1 added
	down, up *autograd.Value // (MixRank, Streams*Width), (Streams*Width, MixRank)
	inject   *autograd.Value // (Streams, Streams*Width), or nil
}

// layer is a layer's weights. The linear weights are in PyTorch's (out, in)
// layout.
type layer struct {
	full          bool
	attnHC, mlpHC hcWeights

	// Linear attention.
	qkv, z, a, b, out *autograd.Value
	norm              *autograd.Value // (LinearValueDim), the gated norm's
	dtBias, negA      *autograd.Value // (LinearValueHeads); negA is -exp(A_log)
	convW             *autograd.Value // (ConvKernel, convDim)

	// Full attention.
	q, k, v, o   *autograd.Value
	qNorm, kNorm *autograd.Value // (HeadDim), with 1 added
	index        *autograd.Value // ((IndexHeads+1)*IndexDim, Width)
	indexQNorm   []float32       // (IndexDim), with 1 added
	indexKNorm   []float32

	// The mixture of experts.
	router                         *autograd.Value // (Experts, Width)
	sharedGate, sharedUp, sharedDn *autograd.Value
	sharedScale                    *autograd.Value // (1, Width)
}

// pleWeights are PLE's, but for the n-gram table.
type pleWeights struct {
	key, value                 *autograd.Value // (Streams*Width, PLEDim), (Width, PLEDim)
	normKey, normQuery, normCv *autograd.Value // (Streams, Width), with 1 added
	convW                      *autograd.Value // (PLEKernel, Streams*Width)
}

// prefixes are what may be put before the text model's tensors' names.
var prefixes = []string{"model.language_model.", "language_model.", "model.", ""}

// Load maps the checkpoint at path, a safetensors file or a directory as
// Hugging Face has it (see array.MapCheckpoint), and prepares the model on
// acc. The dense weights must be BF16, F16 or F32; the experts FP8 with
// 128x128 block scales, BF16 or F16. The computation is in float32. The file
// stays mapped until Close.
func Load(acc toolbox.Accelerator, path string, cfg Config, opts Options) (*Model, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	if opts.ExpertCache == 0 {
		opts.ExpertCache = 4 << 30
	}
	if opts.MaxContext == 0 {
		opts.MaxContext = 32768
	}
	file, err := array.MapCheckpoint(path)
	if err != nil {
		return nil, err
	}
	m := &Model{
		Config: cfg,
		acc:    acc,
		file:   file,
		opts:   opts,
		shared: map[*autograd.Value]bool{},
		zeros:  map[int]*autograd.Value{},
		consts: map[string]*autograd.Value{},
		steps:  map[int]*graphs{},
	}
	if err := m.load(); err != nil {
		m.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}

// loader reads weights, keeping the first error.
type loader struct {
	file   *array.MappedCheckpoint
	prefix string
	err    error
}

func (l *loader) check(name string, shape ...int) bool {
	if l.err != nil {
		return false
	}
	info, ok := l.file.Tensors[name]
	switch {
	case !ok:
		l.err = fmt.Errorf("no tensor %s", name)
	case tensor.Size(info.Shape) != tensor.Size(shape) || len(shape) == 2 && !slices.Equal(info.Shape, shape):
		l.err = fmt.Errorf("%s has shape %v, want %v", name, info.Shape, shape)
	}
	return l.err == nil
}

// matrix is a weight matrix, as it's stored.
func (l *loader) matrix(name string, rows, cols int) *autograd.Value {
	name = l.prefix + name
	if !l.check(name, rows, cols) {
		return nil
	}
	switch dtype := l.file.Tensors[name].DType; dtype {
	case "BF16", "F16":
		bits, _, err := l.file.View16(name)
		if err != nil {
			l.err = err
			return nil
		}
		if dtype == "BF16" {
			return autograd.Concrete16(tensor.BF16, bits, rows, cols)
		}
		return autograd.Concrete16(tensor.F16, bits, rows, cols)
	case "F32":
		a, err := l.file.ReadAF32(name)
		if err != nil {
			l.err = err
			return nil
		}
		a.Shape = []int{rows, cols}
		return autograd.Concrete(a)
	default:
		l.err = fmt.Errorf("%s is %s; only BF16, F16 and F32 are supported", name, dtype)
		return nil
	}
}

// floats reads a tensor of n values, given its shape, into float32s.
func (l *loader) floats(name string, shape ...int) []float32 {
	name = l.prefix + name
	if !l.check(name, shape...) {
		return nil
	}
	a, err := l.file.ReadAF32(name)
	if err != nil {
		l.err = err
		return nil
	}
	return a.V
}

// vector is a weight vector, with add added to it, as a leaf of the given
// shape.
func (l *loader) vector(name string, add float32, shape ...int) *autograd.Value {
	v := l.floats(name, tensor.Size(shape))
	if v == nil {
		return nil
	}
	for i := range v {
		v[i] += add
	}
	return autograd.Concrete(&array.AF32{Shape: slices.Clone(shape), V: v})
}

func (l *loader) hc(name string, cfg Config, inject bool) hcWeights {
	S, W := cfg.Streams, cfg.Width
	h := hcWeights{
		norm: l.vector(name+".hc_norm.weight", 1, S, W),
		down: l.matrix(name+".input_mix_weight_down.weight", cfg.MixRank, S*W),
		up:   l.matrix(name+".input_mix_weight_up.weight", S*W, cfg.MixRank),
	}
	if inject {
		h.inject = l.matrix(name+".block_inject_weight.weight", S, S*W)
	}
	return h
}

// conv reads a depthwise convolution's weights, (channels, 1, kernel), as
// (kernel, channels).
func (l *loader) conv(name string, channels, kernel int) *autograd.Value {
	w := l.floats(name, channels, 1, kernel)
	if w == nil {
		return nil
	}
	out := array.MakeAF32(kernel, channels)
	for ch := range channels {
		for j := range kernel {
			out.V[j*channels+ch] = w[ch*kernel+j]
		}
	}
	return autograd.Concrete(out)
}

func (m *Model) load() error {
	c := m.Config
	for _, p := range prefixes {
		if _, ok := m.file.Tensors[p+"layers.0.mlp.gate.weight"]; ok {
			m.prefix = p
			break
		}
	}
	if _, ok := m.file.Tensors[m.prefix+"layers.0.mlp.gate.weight"]; !ok {
		return fmt.Errorf("not a Qwen4 text model: no tensor layers.0.mlp.gate.weight")
	}
	if _, ok := m.file.Tensors[fmt.Sprintf("%slayers.%d.mlp.gate.weight", m.prefix, c.Layers())]; ok {
		return fmt.Errorf("the checkpoint has more than the %d layers configured", c.Layers())
	}
	l := &loader{file: m.file, prefix: m.prefix}
	if l.check(m.prefix+"embed_tokens.weight", c.VocabSize, c.Width) {
		if dt := m.file.Tensors[m.prefix+"embed_tokens.weight"].DType; dt != "BF16" && dt != "F16" {
			return fmt.Errorf("%sembed_tokens.weight is %s; only BF16 and F16 are supported", m.prefix, dt)
		}
	}
	S, W, dh := c.Streams, c.Width, c.HeadDim
	for i, full := range c.Full {
		p := fmt.Sprintf("layers.%d.", i)
		ly := &layer{
			full:        full,
			attnHC:      l.hc(p+"attn_hyper_connection", c, true),
			mlpHC:       l.hc(p+"mlp_hyper_connection", c, true),
			router:      l.matrix(p+"mlp.gate.weight", c.Experts, W),
			sharedGate:  l.matrix(p+"mlp.shared_expert.gate_proj.weight", c.SharedFF, W),
			sharedUp:    l.matrix(p+"mlp.shared_expert.up_proj.weight", c.SharedFF, W),
			sharedDn:    l.matrix(p+"mlp.shared_expert.down_proj.weight", W, c.SharedFF),
			sharedScale: l.matrix(p+"mlp.shared_expert_gate.weight", 1, W),
		}
		if full {
			a := p + "self_attn."
			ly.q = l.matrix(a+"q_proj.weight", 2*c.Heads*dh, W)
			ly.k = l.matrix(a+"k_proj.weight", c.KVHeads*dh, W)
			ly.v = l.matrix(a+"v_proj.weight", c.KVHeads*dh, W)
			ly.o = l.matrix(a+"o_proj.weight", W, c.Heads*dh)
			ly.qNorm = l.vector(a+"q_norm.weight", 1, dh)
			ly.kNorm = l.vector(a+"k_norm.weight", 1, dh)
			ly.index = l.matrix(a+"indexer.index_qk_proj.weight", (c.IndexHeads+1)*c.IndexDim, W)
			ly.indexQNorm = l.floats(a+"indexer.q_layernorm.weight", c.IndexDim)
			ly.indexKNorm = l.floats(a+"indexer.k_layernorm.weight", c.IndexDim)
			for _, v := range [][]float32{ly.indexQNorm, ly.indexKNorm} {
				for j := range v {
					v[j]++
				}
			}
		} else {
			a := p + "linear_attn."
			ly.qkv = l.matrix(a+"in_proj_qkv.weight", c.convDim(), W)
			ly.z = l.matrix(a+"in_proj_z.weight", c.valueDim(), W)
			ly.a = l.matrix(a+"in_proj_a.weight", c.LinearValueHeads, W)
			ly.b = l.matrix(a+"in_proj_b.weight", c.LinearValueHeads, W)
			ly.out = l.matrix(a+"out_proj.weight", W, c.valueDim())
			ly.norm = l.vector(a+"norm.weight", 0, c.LinearValueDim)
			ly.dtBias = l.vector(a+"dt_bias", 0, c.LinearValueHeads)
			ly.convW = l.conv(a+"conv1d.weight", c.convDim(), c.ConvKernel)
			if aLog := l.floats(a+"A_log", c.LinearValueHeads); aLog != nil {
				for j, x := range aLog {
					aLog[j] = -float32(math.Exp(float64(x)))
				}
				ly.negA = autograd.Concrete(&array.AF32{Shape: []int{c.LinearValueHeads}, V: aLog})
			}
		}
		m.layers = append(m.layers, ly)
	}
	m.mixer = l.hc("hyper_connection_mixer", c, false)
	if _, ok := m.file.Tensors["lm_head.weight"]; ok {
		hl := &loader{file: m.file, err: l.err}
		m.head = hl.matrix("lm_head.weight", c.VocabSize, W)
		l.err = hl.err
	} else {
		m.head = l.matrix("embed_tokens.weight", c.VocabSize, W) // tied
	}
	if c.PLELayer >= 0 {
		p := fmt.Sprintf("layers.%d.ple.", c.PLELayer)
		m.pleW = pleWeights{
			key:       l.matrix(p+"key_proj.weight", S*W, c.PLEDim),
			value:     l.matrix(p+"value_proj.weight", W, c.PLEDim),
			normKey:   l.vector(p+"norm_key.weight", 1, S, W),
			normQuery: l.vector(p+"norm_query.weight", 1, S, W),
			normCv:    l.vector(p+"norm_conv.weight", 1, S, W),
			convW:     l.conv(p+"conv1d.weight", S*W, c.PLEKernel),
		}
	}
	if l.err != nil {
		return l.err
	}
	if c.PLELayer >= 0 {
		var err error
		if m.ple, err = loadPLETable(m.file, m.prefix, c); err != nil {
			return err
		}
	}
	var err error
	if m.experts, err = newExpertCache(m.acc, m.file, m.prefix, c); err != nil {
		return err
	}
	m.experts.setCapacity(int(m.opts.ExpertCache/m.experts.bytes()), min(c.Experts, appendChunk*c.ExpertsPerToken))

	m.meanS = m.constant(1/float32(S), 1, S)
	m.dotW = m.constant(float32(1/math.Sqrt(float64(W))), 1, W)
	weights := m.weights()
	for _, v := range weights {
		m.shared[v] = true
	}
	if err := autograd.AllocateValues(m.acc, weights); err != nil {
		return fmt.Errorf("while uploading the weights: %w", err)
	}
	for _, v := range weights {
		if err := v.DropInit(); err != nil {
			return err
		}
	}
	return m.initState()
}

// weights returns the model's weights on the accelerator.
func (m *Model) weights() []*autograd.Value {
	var vs []*autograd.Value
	hc := func(h hcWeights) { vs = append(vs, h.norm, h.down, h.up, h.inject) }
	for _, l := range m.layers {
		hc(l.attnHC)
		hc(l.mlpHC)
		vs = append(vs, l.qkv, l.z, l.a, l.b, l.out, l.norm, l.dtBias, l.negA, l.convW,
			l.q, l.k, l.v, l.o, l.qNorm, l.kNorm, l.index,
			l.router, l.sharedGate, l.sharedUp, l.sharedDn, l.sharedScale)
	}
	hc(m.mixer)
	p := m.pleW
	vs = append(vs, m.head, p.key, p.value, p.normKey, p.normQuery, p.normCv, p.convW)
	return slices.DeleteFunc(vs, func(v *autograd.Value) bool { return v == nil })
}

// constant returns a shared leaf of the given shape, all v.
func (m *Model) constant(v float32, shape ...int) *autograd.Value {
	key := fmt.Sprint(v, shape)
	c, ok := m.consts[key]
	if !ok {
		a := array.MakeAF32(shape...)
		for i := range a.V {
			a.V[i] = v
		}
		c = autograd.Concrete(a)
		m.consts[key] = c
		m.shared[c] = true
	}
	return c
}

// linear is autograd.Linear without a bias. (autograd.Linear would make a
// zero bias for each graph.)
func (m *Model) linear(x, w *autograd.Value) *autograd.Value {
	b, ok := m.zeros[w.Shape[0]]
	if !ok {
		b = autograd.Concrete(array.MakeAF32(w.Shape[0]))
		m.zeros[w.Shape[0]] = b
		m.shared[b] = true
	}
	return autograd.Linear(x, w, b)
}

// initState allocates the state of the linear layers and PLE, and the full
// layers' index keys.
func (m *Model) initState() error {
	c := m.Config
	m.conv = make([]*autograd.Value, c.Layers())
	m.ssm = make([]*autograd.Value, c.Layers())
	m.qsa = make([]*qsaState, c.Layers())
	var vs []*autograd.Value
	for i, full := range c.Full {
		if full {
			m.qsa[i] = &qsaState{}
			continue
		}
		if c.ConvKernel > 1 {
			m.conv[i] = autograd.Zeros(c.ConvKernel-1, c.convDim())
			vs = append(vs, m.conv[i])
		}
		m.ssm[i] = autograd.Zeros(c.LinearValueHeads, c.LinearKeyDim, c.LinearValueDim)
		vs = append(vs, m.ssm[i])
	}
	if c.PLELayer >= 0 && c.pleHistory() > 0 {
		m.pleConv = autograd.Zeros(c.pleHistory(), c.mixed())
		vs = append(vs, m.pleConv)
	}
	for _, v := range vs {
		m.shared[v] = true
	}
	return autograd.AllocateValues(m.acc, vs)
}

// resetState zeroes the state, for a new context.
func (m *Model) resetState() error {
	for _, v := range slices.Concat(m.conv, m.ssm, []*autograd.Value{m.pleConv}) {
		if v == nil {
			continue
		}
		if err := v.Set(m.acc, array.MakeAF32(v.Shape...)); err != nil {
			return err
		}
	}
	for _, q := range m.qsa {
		if q != nil {
			q.reset()
		}
	}
	m.pos = 0
	return nil
}

// kvCache holds the keys and values of the tokens in the context, for each
// full layer: (1, KVHeads, size, HeadDim), with the keys after RoPE, their
// features permuted as buildAttention does.
type kvCache struct {
	size int
	k, v []*autograd.Value // by layer; nil for linear layers
}

func (c *kvCache) values() []*autograd.Value {
	return slices.DeleteFunc(slices.Concat(c.k, c.v), func(v *autograd.Value) bool { return v == nil })
}

// graphs are the model applied to n tokens that follow cache tokens of the
// context, whose keys and values are in a kvCache of that size (or none, if
// it's 0). Each layer runs in stages, between which the host does its part:
// it routes the tokens to the experts, and chooses the keys that QSA
// attends to.
type graphs struct {
	n, cache int
	in       *autograd.Inferrer // for the final mixer and the logits

	res      *autograd.Value // the residual streams, (n, Streams*Width), carried from layer to layer
	emb      *autograd.Value // PLE's embeddings of the tokens, (n, PLEDim)
	cos, sin *autograd.Value // the rotations of the tokens' positions, (n, HeadDim/2)
	mask     *autograd.Value // which keys each query sees, (G*n, cache+n), or (G, cache) if inPlace

	// inPlace is whether the graphs add their token's keys and values to the
	// cache themselves, and attend to them there, rather than to a copy of
	// the cache with them at the end. Graphs for one token do.
	inPlace bool

	layers []*layerGraphs
	// The experts, by the sizes of their batches (see expertGraph), which
	// all the layers share, each borrowing its experts' input as xIn.
	xIn     *autograd.Value
	experts map[string]*expertGraph
	out     *autograd.Value // the final mixer's output, (n, Width)
	logits  *autograd.Value // (1 or n, VocabSize)
}

type layerGraphs struct {
	// in are the Inferrers for the layer's stages: the mixing before full
	// attention, the attention, and the combining after the experts. Each
	// keeps the tensors of its own stage, which an Inferrer shared by
	// graphs of different sizes would free and allocate again each time.
	in [3]*autograd.Inferrer

	// Full attention runs in two parts: first the mixing of its input,
	// whose index keys are needed to choose the keys it sees.
	h, inj, idx *autograd.Value // roots
	hIn, injIn  *autograd.Value // borrowing h and inj

	// Then the attention, or the linear attention, and the mixing of the
	// experts' input. rA is the residual after the attention; x the
	// experts' input, (n, Width); inj2 how much of their output goes to
	// each stream, (n, Streams); route the router's logits, (n, Experts);
	// and sh the shared expert's output, (n, Width), into which the
	// others' are added.
	rA, x, inj2, route, sh *autograd.Value
	conv, pleConv          *autograd.Value // new convolution states, to copy into the model's
	k, v                   *autograd.Value // the tokens' keys and values, (1, KVHeads, n, HeadDim), unless inPlace

	// The residual after the experts.
	rAIn, inj2In, shIn *autograd.Value // borrowing rA, inj2 and sh
	rB                 *autograd.Value
}

// expertGraph runs experts, each on a batch of the tokens, which it gathers
// from x. Each batch is a power of 2, padded with token -1, so that few
// graphs are needed.
type expertGraph struct {
	in       *autograd.Inferrer
	ids, wts []*autograd.Value    // (batch), the tokens; (batch, 1, 1), their weights
	w        [][3]*autograd.Value // gate, up and down, borrowing the cache's
	out      []*autograd.Value    // (batch, Width), weighted
}

// roots returns all the graphs' roots, for releasing them.
func (g *graphs) roots() []*autograd.Value {
	vs := []*autograd.Value{g.res, g.emb, g.cos, g.sin, g.mask, g.out, g.logits, g.xIn}
	for _, l := range g.layers {
		vs = append(vs, l.roots()...)
	}
	for _, e := range g.experts {
		vs = append(vs, e.out...)
	}
	return vs
}

// close frees the tensors that the graphs' Inferrers keep.
func (g *graphs) close() {
	g.in.Close()
	for _, l := range g.layers {
		l.close()
	}
	for _, e := range g.experts {
		e.in.Close()
	}
}

func (l *layerGraphs) close() {
	for _, in := range l.in {
		in.Close()
	}
}

func (l *layerGraphs) roots() []*autograd.Value {
	vs := []*autograd.Value{l.h, l.inj, l.idx, l.hIn, l.injIn, l.rA, l.x, l.inj2, l.route, l.sh, l.conv, l.pleConv, l.k, l.v, l.rAIn, l.inj2In, l.shIn, l.rB}
	return vs
}

// release frees what roots hold on the accelerator, and what they depend
// on, but not what graphs share, nor keep.
func (m *Model) release(keep []*autograd.Value, roots ...*autograd.Value) {
	roots = slices.DeleteFunc(slices.Clone(roots), func(v *autograd.Value) bool { return v == nil })
	for _, v := range autograd.TopologicalSort(roots) {
		if !m.shared[v] && !slices.Contains(keep, v) {
			autograd.Release(v)
		}
	}
}

// inputs are the graphs' inputs, which all the layers share.
func (g *graphs) inputs() []*autograd.Value {
	return []*autograd.Value{g.res, g.emb, g.cos, g.sin, g.mask}
}

func leaf(shape ...int) *autograd.Value { return autograd.Zeros(shape...) }

// build makes the graphs for n tokens after a cache of the given size (none
// if 0). The experts' graphs are made as they're needed.
func (m *Model) build(n, cache int, all bool) *graphs {
	c := m.Config
	G := c.Heads / c.KVHeads
	inPlace := n == 1 && cache > 0
	keys := cache + n
	if inPlace {
		keys = cache
		if m.slots == nil {
			m.slots = autograd.Zeros(1, c.KVHeads, 1)
			m.shared[m.slots] = true
		}
	}
	g := &graphs{
		n: n, cache: cache, inPlace: inPlace,
		in:      autograd.NewInferrer(m.acc),
		xIn:     leaf(n, c.Width),
		experts: map[string]*expertGraph{},
		res:     leaf(n, c.mixed()),
		cos:     leaf(n, c.HeadDim/2),
		sin:     leaf(n, c.HeadDim/2),
		mask:    leaf(G*n, keys),
	}
	if m.ple != nil {
		g.emb = leaf(n, c.PLEDim)
	}
	for i, l := range m.layers {
		lg := &layerGraphs{}
		for s := range lg.in {
			lg.in[s] = autograd.NewInferrer(m.acc)
		}
		r := g.res
		if i == c.PLELayer {
			r, lg.pleConv = m.buildPLE(g, r)
		}
		var out *autograd.Value
		if l.full {
			lg.h, lg.inj = m.hcMix(r, l.attnHC, n)
			lg.idx = m.linear(lg.h, l.index)
			lg.hIn, lg.injIn = leaf(n, c.Width), leaf(n, c.Streams)
			out, lg.k, lg.v = m.buildAttention(g, i, lg.hIn)
			lg.rA = m.combine(r, out, lg.injIn, n)
		} else {
			h, inj := m.hcMix(r, l.attnHC, n)
			out, lg.conv = m.buildLinear(i, h, n)
			lg.rA = m.combine(r, out, inj, n)
		}
		lg.x, lg.inj2 = m.hcMix(lg.rA, l.mlpHC, n)
		lg.route = m.linear(lg.x, l.router)
		gated := autograd.Mul(autograd.Activate(act.SiLU, m.linear(lg.x, l.sharedGate)), m.linear(lg.x, l.sharedUp))
		scale := autograd.Activate(act.Sigmoid, m.linear(lg.x, l.sharedScale)) // (n, 1)
		lg.sh = scaleRows(scale, m.linear(gated, l.sharedDn))

		lg.rAIn, lg.inj2In, lg.shIn = leaf(n, c.mixed()), leaf(n, c.Streams), leaf(n, c.Width)
		lg.rB = m.combine(lg.rAIn, lg.shIn, lg.inj2In, n)
		g.layers = append(g.layers, lg)
	}
	g.out, _ = m.hcMix(g.res, m.mixer, n)
	x := g.out
	if !all && n > 1 {
		x = autograd.Slice(x, 0, n-1, 1)
	}
	g.logits = m.linear(x, m.head)
	return g
}

// scaleRows multiplies each row of x, (n, d), by s, (n, 1).
func scaleRows(s, x *autograd.Value) *autograd.Value {
	n, d := x.Shape[0], x.Shape[1]
	return autograd.Reshape(autograd.MatMul(autograd.Reshape(s, n, 1, 1), autograd.Reshape(x, n, 1, d), matmul.Params{}), n, d)
}

// hcMix mixes the residual streams r, (n, Streams*Width), into a layer's
// input, (n, Width), as transformers' Qwen4ExpTextGatedResidual does; and
// computes how much of the layer's output to add to each, (n, Streams), if
// w has an injection.
func (m *Model) hcMix(r *autograd.Value, w hcWeights, n int) (mixed, inj *autograd.Value) {
	c := m.Config
	S, W := c.Streams, c.Width
	xn := autograd.Mul(autograd.Normalize(autograd.Reshape(r, n, S, W), c.Eps, false), w.norm)
	flat := autograd.Reshape(xn, n, S*W)
	lo := autograd.Activate(act.SiLU, autograd.Mul(m.linear(flat, w.down), m.constant(1/float32(S), c.MixRank)))
	gate := autograd.Activate(act.Sigmoid, m.linear(lo, w.up))
	prod := autograd.Mul(autograd.Reshape(gate, n, S, W), xn)
	// The mean over the streams.
	mixed = autograd.Reshape(m.linear(autograd.Permute(prod, 0, 2, 1), m.meanS), n, W)
	if w.inject != nil {
		inj = autograd.Activate(act.Sigmoid, autograd.Mul(m.linear(flat, w.inject), m.constant(1/float32(S), S)))
		inj = autograd.Mul(inj, m.constant(2, S))
	}
	return mixed, inj
}

// combine adds a layer's output, (n, Width), to the residual streams r,
// weighted for each by inj, (n, Streams).
func (m *Model) combine(r, out, inj *autograd.Value, n int) *autograd.Value {
	S, W := m.Config.Streams, m.Config.Width
	add := autograd.MatMul(autograd.Reshape(inj, n, S, 1), autograd.Reshape(out, n, 1, W), matmul.Params{})
	return autograd.Add(r, autograd.Reshape(add, n, S*W))
}

// conv is a causal depthwise convolution over x, (n, channels), whose inputs
// before it are the rows of state: for each output, the sum over j of the
// input dilation*(kernel-1-j) before it, times w[j], w being (kernel,
// channels). It returns the inputs to keep for the next tokens.
func conv(x, state, w *autograd.Value, dilation int) (y, next *autograd.Value) {
	n, ch, kernel := x.Shape[0], x.Shape[1], w.Shape[0]
	padded := x
	if state != nil {
		padded = autograd.Concat(0, state, x)
		next = autograd.Slice(padded, 0, n, state.Shape[0])
	}
	for j := range kernel {
		term := autograd.Mul(autograd.Slice(padded, 0, j*dilation, n), autograd.Reshape(autograd.Slice(w, 0, j, 1), ch))
		if y == nil {
			y = term
		} else {
			y = autograd.Add(y, term)
		}
	}
	return y, next
}

// buildPLE adds PLE's embeddings to the residual streams r, as
// transformers' Qwen4ExpTextPLELayer does.
func (m *Model) buildPLE(g *graphs, r *autograd.Value) (out, next *autograd.Value) {
	c, p, n := m.Config, m.pleW, g.n
	S, W := c.Streams, c.Width
	norm := func(x, w *autograd.Value) *autograd.Value {
		return autograd.Mul(autograd.Normalize(autograd.Reshape(x, n, S, W), c.Eps, false), w)
	}
	key := norm(m.linear(g.emb, p.key), p.normKey)
	query := norm(r, p.normQuery)
	gate := m.linear(autograd.Mul(key, query), m.dotW) // (n, S, 1)
	gate = autograd.Activate(act.Sigmoid, autograd.Activate(act.SignedSqrt, gate))
	value := m.linear(g.emb, p.value)
	gv := autograd.MatMul(gate, autograd.Reshape(value, n, 1, W), matmul.Params{}) // (n, S, W)
	y, next := conv(autograd.Reshape(norm(gv, p.normCv), n, S*W), m.pleConv, p.convW, c.NGram)
	return autograd.Add(r, autograd.Add(autograd.Reshape(gv, n, S*W), autograd.Activate(act.SiLU, y))), next
}

// buildLinear builds layer i's Gated DeltaNet, on its input h, (n, Width),
// continuing from its state.
func (m *Model) buildLinear(i int, h *autograd.Value, n int) (out, next *autograd.Value) {
	c, l := m.Config, m.layers[i]
	y, next := conv(m.linear(h, l.qkv), m.conv[i], l.convW, 1)
	parts := autograd.Split(autograd.Activate(act.SiLU, y), 1, c.keyDim(), c.keyDim(), c.valueDim())

	// The queries and keys are scaled to unit length (HF's l2norm, eps
	// 1e-6), as an RMSNorm with a constant weight; the queries are also
	// scaled by 1/sqrt(Dk).
	dk := c.LinearKeyDim
	l2 := func(x *autograd.Value, scale float32) *autograd.Value {
		return autograd.RMSNorm(autograd.Reshape(x, n, c.LinearKeyHeads, dk), m.constant(scale, dk), 1e-6/float32(dk))
	}
	q := l2(parts[0], 1/float32(dk))
	k := l2(parts[1], float32(1/math.Sqrt(float64(dk))))
	v := autograd.Reshape(parts[2], n, c.LinearValueHeads, c.LinearValueDim)

	beta := autograd.Activate(act.Sigmoid, m.linear(h, l.b))
	g := autograd.Mul(autograd.Activate(act.Softplus, autograd.Add(m.linear(h, l.a), l.dtBias)), l.negA)
	o := autograd.GatedDeltaRuleState(q, k, v, g, beta, m.ssm[i])

	gateAct := act.Sigmoid
	if c.SiLUGate {
		gateAct = act.SiLU
	}
	z := autograd.Reshape(m.linear(h, l.z), n, c.LinearValueHeads, c.LinearValueDim)
	o = autograd.Mul(autograd.RMSNorm(o, l.norm, c.Eps), autograd.Activate(gateAct, z))
	return m.linear(autograd.Reshape(o, n, c.valueDim()), l.out), next
}

// buildAttention builds layer i's attention, on its input h, (n, Width).
//
// Its RoPE rotates features j and j + RotaryDim/2 of each head together, for
// j < RotaryDim/2, while Rope rotates adjacent features. So the queries and
// keys are permuted to put those pairs together before Rope. Attention only
// uses their dot products, which the order doesn't change, so they're not
// permuted back.
//
// Grouped-query attention stacks the query heads that share a key head, as in
// package qwen3: query t*G+j is token t's query head (key head)*G+j.
func (m *Model) buildAttention(g *graphs, i int, h *autograd.Value) (out, k, v *autograd.Value) {
	c, l, n := m.Config, m.layers[i], g.n
	G, dh, r := c.Heads/c.KVHeads, c.HeadDim, c.RotaryDim
	qg := autograd.Split(autograd.Reshape(m.linear(h, l.q), n, c.Heads, 2*dh), 2, dh, dh)
	rope := func(x, norm *autograd.Value, heads int) *autograd.Value {
		x = autograd.Mul(autograd.Normalize(x, c.Eps, false), norm)
		x = autograd.Permute(autograd.Reshape(x, n, heads, dh/r, 2, r/2), 0, 1, 2, 4, 3)
		return autograd.Rope(autograd.Reshape(x, n, heads, dh), g.cos, g.sin)
	}
	// (n, KVHeads, dh) to (1, KVHeads, n, dh).
	byHead := func(x *autograd.Value) *autograd.Value {
		return autograd.Permute(autograd.Reshape(x, 1, n, c.KVHeads, dh), 0, 2, 1, 3)
	}
	q := rope(qg[0], l.qNorm, c.Heads)
	k = byHead(rope(autograd.Reshape(m.linear(h, l.k), n, c.KVHeads, dh), l.kNorm, c.KVHeads))
	v = byHead(autograd.Reshape(m.linear(h, l.v), n, c.KVHeads, dh))
	keys, values := k, v
	if g.inPlace {
		keys, values = autograd.AddRows(m.cache.k[i], m.slots, k), autograd.AddRows(m.cache.v[i], m.slots, v)
		k, v = nil, nil
	} else if g.cache > 0 {
		keys, values = autograd.Concat(2, m.cache.k[i], k), autograd.Concat(2, m.cache.v[i], v)
	}
	q = autograd.Reshape(autograd.Permute(autograd.Reshape(q, 1, n, c.KVHeads, G, dh), 0, 2, 1, 3, 4), 1, c.KVHeads, n*G, dh)
	scores := autograd.MatMul(q, keys, matmul.Params{TransB: true, Scale: float32(1 / math.Sqrt(float64(dh)))})
	a := autograd.MatMul(autograd.Softmax(autograd.Add(scores, g.mask)), values, matmul.Params{})
	a = autograd.Permute(autograd.Reshape(a, 1, c.KVHeads, n, G, dh), 0, 2, 1, 3, 4)
	a = autograd.Mul(autograd.Reshape(a, n, c.Heads*dh), autograd.Activate(act.Sigmoid, autograd.Reshape(qg[1], n, c.Heads*dh)))
	return m.linear(a, l.o), k, v
}

// ropeTables returns the rotations of positions pos to pos+n-1, (n,
// HeadDim/2), for the features as buildAttention permutes them: pair p is
// feature pair p of the first RotaryDim, rotated by p * theta^(-2p/RotaryDim),
// and the pairs after them aren't rotated. The angles are rounded to float32
// at each step, as PyTorch computes them.
func ropeTables(c Config, pos, n int) (cos, sin *array.AF32) {
	half, rhalf := c.HeadDim/2, c.RotaryDim/2
	cos, sin = array.MakeAF32(n, half), array.MakeAF32(n, half)
	for t := range n {
		for p := range half {
			if p >= rhalf {
				cos.V[t*half+p] = 1
				continue
			}
			freq := 1 / float32(math.Pow(c.Theta, float64(float32(2*p)/float32(c.RotaryDim))))
			a := float64(freq * float32(pos+t))
			cos.V[t*half+p], sin.V[t*half+p] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	return cos, sin
}

// mask returns the attention mask of a graph of n tokens at positions from
// pos, after a cache of the given size (or none): query t*G+j sees the keys
// that allowed(t) says, of positions up to pos+t, nil meaning all of them. The
// tokens' keys follow the cached ones, or, if inPlace, are among them.
func mask(G, n, cache, pos int, inPlace bool, allowed func(t int) []bool) *array.AF32 {
	keys, end := cache+n, pos // end is the end of the cached keys
	if inPlace {
		keys, end = cache, pos+n
	}
	out := array.MakeAF32(G*n, keys)
	for t := range n {
		row := out.V[t*G*keys:][:keys]
		var ok []bool
		if allowed != nil {
			ok = allowed(t)
		}
		for j := range row {
			p := j // the key's position
			if j >= cache {
				p = pos + j - cache
			} else if j >= end {
				row[j] = autograd.MaskedScore
				continue
			}
			if p > pos+t || ok != nil && !ok[p] {
				row[j] = autograd.MaskedScore
			}
		}
		for i := 1; i < G; i++ {
			copy(out.V[(t*G+i)*keys:][:keys], row)
		}
	}
	return out
}

// appendChunk is the most tokens that run through the model at once. With a long
// context, it's fewer: see llm.PromptChunk.
const appendChunk = 256

// MaxContext returns the most tokens that the context can hold.
func (m *Model) MaxContext() int { return m.opts.MaxContext }

// Len returns the number of tokens in the context.
func (m *Model) Len() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.tokens)
}

// Truncate drops the context after its first n tokens, so that the next
// Append continues from there. Truncate(0) starts a new context.
//
// The linear attention layers' state can't be rewound, so the next Append
// runs the first n tokens again, unless n is all of them.
func (m *Model) Truncate(n int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if n < 0 || n > len(m.tokens) {
		panic(fmt.Sprintf("qwen4: can't truncate a context of %d tokens to %d", len(m.tokens), n))
	}
	if n < m.pos {
		m.pos = -1
	}
	m.tokens = m.tokens[:n]
}

// Append adds tokens to the context, and returns the scores (logits) of the
// token that follows them, (VocabSize).
func (m *Model) Append(tokens []int) ([]float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	logits, err := m.append(tokens, false)
	if err != nil {
		return nil, err
	}
	return logits.V, nil
}

// append is Append, returning the logits of every token if all, (n,
// VocabSize), or else of the last, (1, VocabSize).
func (m *Model) append(tokens []int, all bool) (*array.AF32, error) {
	if m.file == nil {
		return nil, fmt.Errorf("qwen4: the model is closed")
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("qwen4: no tokens")
	}
	for _, t := range tokens {
		if t < 0 || t >= m.Config.VocabSize {
			return nil, fmt.Errorf("qwen4: token %d is not in the vocabulary", t)
		}
	}
	if len(m.tokens)+len(tokens) > m.opts.MaxContext {
		return nil, fmt.Errorf("qwen4: %d more tokens would exceed the context of %d (with %d already)", len(tokens), m.opts.MaxContext, len(m.tokens))
	}
	old := len(m.tokens)
	if m.pos < 0 {
		if err := m.resetState(); err != nil {
			return nil, err
		}
	}
	// Run the tokens the state doesn't have yet (after Truncate), and then
	// the new ones.
	m.tokens = append(m.tokens, tokens...)
	defer llm.PromptBF16(m.acc, len(m.tokens)-m.pos, m.opts.FP32)()
	var outs []*array.AF32
	for m.pos < len(m.tokens) {
		start := m.pos
		end := min(start+llm.PromptChunk(appendChunk, m.Config.Heads, 2*start), len(m.tokens))
		if start < old && end > old {
			end = old // keep the new tokens' logits together
		}
		want := all && start >= old
		out, err := m.step(m.tokens[start:end], want || end == len(m.tokens))
		if err != nil {
			m.tokens, m.pos = m.tokens[:old], -1
			return nil, err
		}
		if want || end == len(m.tokens) && !all {
			outs = append(outs, out)
		}
	}
	if !all {
		last := outs[len(outs)-1]
		v := last.V[len(last.V)-m.Config.VocabSize:]
		return &array.AF32{Shape: []int{1, m.Config.VocabSize}, V: v}, nil
	}
	n := 0
	for _, o := range outs {
		n += o.Shape[0]
	}
	logits := &array.AF32{Shape: []int{n, m.Config.VocabSize}}
	for _, o := range outs {
		logits.V = append(logits.V, o.V...)
	}
	return logits, nil
}

// step runs tokens, which follow those of the state, through the model,
// adding them to the state, and returns the logits of each if all, or else of
// the last.
func (m *Model) step(tokens []int, all bool) (*array.AF32, error) {
	c := m.Config
	n, pos := len(tokens), m.pos
	if err := m.clearAfter(pos); err != nil {
		return nil, err
	}
	if err := m.reserve(pos + n); err != nil {
		return nil, err
	}
	cache := 0
	if pos > 0 {
		cache = m.cache.size
	}
	// The graphs for one token are kept (for which all makes no
	// difference); others are made for each step.
	g := m.steps[cache]
	keep := n == 1 && cache > 0
	if !keep || g == nil {
		g = m.build(n, cache, all)
		if keep {
			m.steps[cache] = g
		} else {
			defer g.close()
			defer m.release(nil, g.roots()...)
		}
	}

	// The inputs.
	x, err := m.embed(tokens)
	if err != nil {
		return nil, err
	}
	cos, sin := ropeTables(c, pos, n)
	G := c.Heads / c.KVHeads
	inputs := []struct {
		v *autograd.Value
		a *array.AF32
	}{{g.res, x}, {g.cos, cos}, {g.sin, sin}}
	needQSA := c.qsaNeeded(pos + n)
	if !needQSA {
		inputs = append(inputs, struct {
			v *autograd.Value
			a *array.AF32
		}{g.mask, mask(G, n, cache, pos, g.inPlace, nil)})
	}
	if m.ple != nil {
		inputs = append(inputs, struct {
			v *autograd.Value
			a *array.AF32
		}{g.emb, m.ple.embed(m.tokens[:pos], tokens)})
	}
	for _, in := range inputs {
		if err := in.v.Set(m.acc, in.a); err != nil {
			return nil, err
		}
	}

	if g.inPlace {
		// The rows of the caches, seen as (KVHeads*size, HeadDim).
		slots := array.MakeAF32(m.slots.Shape...)
		for h := range slots.V {
			slots.V[h] = float32(h*cache + pos)
		}
		if err := m.slots.Set(m.acc, slots); err != nil {
			return nil, err
		}
	}
	// Even if it fails, a layer may write to the cache.
	m.written = pos + n

	for i := range m.layers {
		if err := m.runLayer(g, i, pos, needQSA); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if m.Trace != nil {
			if err := m.Trace(fmt.Sprintf("layers.%d", i), g.layers[i].rB); err != nil {
				return nil, err
			}
		}
		if !keep {
			// Its output is in g.res now. (Releasing waits for the
			// accelerator, as the layer already has, for the router.)
			m.release(g.inputs(), g.layers[i].roots()...)
			g.layers[i].close()
			// The experts' graphs too: each layer is likely to need
			// different ones.
			for key, eg := range g.experts {
				m.release(nil, eg.out...)
				eg.in.Close()
				delete(g.experts, key)
			}
		}
	}
	if err := g.in.Infer([]*autograd.Value{g.out, g.logits}); err != nil {
		return nil, err
	}
	if m.Trace != nil {
		if err := m.Trace("out", g.out); err != nil {
			return nil, err
		}
	}
	m.pos += n
	logits := array.MakeAF32(g.logits.Shape...)
	if err := g.logits.Get(logits); err != nil {
		return nil, err
	}
	return logits, nil
}

// runLayer runs layer i of the graphs, on tokens at positions from pos,
// leaving its output in g.res.
func (m *Model) runLayer(g *graphs, i, pos int, needQSA bool) error {
	c, l, lg, n := m.Config, m.layers[i], g.layers[i], g.n
	acc := m.acc
	var roots []*autograd.Value
	if l.full {
		if err := lg.in[0].Infer([]*autograd.Value{lg.h, lg.inj, lg.idx}); err != nil {
			return err
		}
		if err := lg.hIn.Borrow(acc, lg.h.Y); err != nil {
			return err
		}
		if err := lg.injIn.Borrow(acc, lg.inj.Y); err != nil {
			return err
		}
		if needQSA {
			if err := m.chooseKeys(g, i, pos); err != nil {
				return err
			}
		}
		if !g.inPlace {
			roots = append(roots, lg.k, lg.v)
		}
	}
	roots = append(roots, lg.rA, lg.x, lg.inj2, lg.route, lg.sh)
	for _, v := range []*autograd.Value{lg.conv, lg.pleConv} {
		if v != nil {
			roots = append(roots, v)
		}
	}
	if err := lg.in[1].Infer(roots); err != nil {
		return err
	}
	if l.full {
		if err := m.write(g, i); err != nil {
			return err
		}
	}
	for _, s := range [][2]*autograd.Value{{m.conv[i], lg.conv}, {m.pleConv, lg.pleConv}} {
		if s[1] != nil {
			if err := acc.Copy(s[0].Y, s[1].Y); err != nil {
				return err
			}
		}
	}

	// The experts.
	route := array.MakeAF32(n, c.Experts)
	if err := lg.route.Get(route); err != nil {
		return err
	}
	if l.full && !needQSA {
		if err := m.addIndexKeys(lg, i); err != nil {
			return err
		}
	}
	if err := m.runExperts(g, i, lg, route); err != nil {
		return err
	}

	for _, b := range [][2]*autograd.Value{{lg.rAIn, lg.rA}, {lg.inj2In, lg.inj2}, {lg.shIn, lg.sh}} {
		if err := b[0].Borrow(acc, b[1].Y); err != nil {
			return err
		}
	}
	if err := lg.in[2].Infer([]*autograd.Value{lg.rB}); err != nil {
		return err
	}
	return acc.Copy(g.res.Y, lg.rB.Y)
}

// indexOutputs downloads layer i's index projections of the tokens, (n,
// (IndexHeads+1)*IndexDim), and adds their index keys to the layer's.
func (m *Model) indexOutputs(lg *layerGraphs, i int) (*array.AF32, error) {
	c := m.Config
	idx := array.MakeAF32(lg.idx.Shape...)
	if err := lg.idx.Get(idx); err != nil {
		return nil, err
	}
	w := (c.IndexHeads + 1) * c.IndexDim
	raw := make([]float32, 0, idx.Shape[0]*c.IndexDim)
	for t := 0; t < len(idx.V); t += w {
		raw = append(raw, idx.V[t+c.IndexHeads*c.IndexDim:t+w]...)
	}
	m.qsa[i].add(c, m.layers[i].indexKNorm, raw)
	return idx, nil
}

// addIndexKeys adds the tokens' index keys to layer i's, when QSA doesn't
// need them yet.
func (m *Model) addIndexKeys(lg *layerGraphs, i int) error {
	_, err := m.indexOutputs(lg, i)
	return err
}

// chooseKeys adds the tokens' index keys to layer i's, and sets the mask to
// the keys that QSA chooses for each token's queries.
func (m *Model) chooseKeys(g *graphs, i, pos int) error {
	c, n := m.Config, g.n
	idx, err := m.indexOutputs(g.layers[i], i)
	if err != nil {
		return err
	}
	w := (c.IndexHeads + 1) * c.IndexDim
	qn := c.IndexHeads * c.IndexDim
	allowed := func(t int) []bool {
		q := slices.Clone(idx.V[t*w : t*w+qn])
		indexQueries(c, q, m.layers[i].indexQNorm, pos+t)
		return m.qsa[i].allowed(c, q, pos+t)
	}
	return g.mask.Set(m.acc, mask(c.Heads/c.KVHeads, n, g.cache, pos, g.inPlace, allowed))
}

// route returns the experts that each token goes to, and their weights, as
// transformers' Qwen4ExpTextTopKRouter does: the top ExpertsPerToken by the
// softmax of the logits, (n, Experts), with their probabilities scaled to
// sum to 1.
func route(c Config, logits *array.AF32) ([][]int, [][]float32) {
	n, E, k := logits.Shape[0], c.Experts, c.ExpertsPerToken
	experts, weights := make([][]int, n), make([][]float32, n)
	order := make([]int, E)
	for t := range n {
		row := logits.V[t*E : (t+1)*E]
		top := slices.Max(row)
		var sum float64
		probs := make([]float64, E)
		for e, x := range row {
			probs[e] = math.Exp(float64(x - top))
			sum += probs[e]
		}
		for e := range order {
			order[e] = e
		}
		sort.SliceStable(order, func(a, b int) bool { return row[order[a]] > row[order[b]] })
		var topSum float64
		for _, e := range order[:k] {
			topSum += probs[e] / sum
		}
		for _, e := range order[:k] {
			experts[t] = append(experts[t], e)
			weights[t] = append(weights[t], float32(probs[e]/sum/topSum))
		}
	}
	return experts, weights
}

// expertBatch is the tokens that go to an expert, and their weights.
type expertBatch struct {
	expert  int
	tokens  []int
	weights []float32
}

// batchSize returns the power of 2 that a batch of n tokens is padded to.
func batchSize(n int) int {
	b := 1
	for b < n {
		b *= 2
	}
	return b
}

// runExperts runs the experts that the router's logits choose for each
// token, adding their weighted outputs to lg.sh.
func (m *Model) runExperts(g *graphs, i int, lg *layerGraphs, logits *array.AF32) error {
	c := m.Config
	experts, weights := route(c, logits)
	byExpert := map[int]*expertBatch{}
	var batches []*expertBatch
	for t := range experts {
		for j, e := range experts[t] {
			b, ok := byExpert[e]
			if !ok {
				b = &expertBatch{expert: e}
				byExpert[e] = b
				batches = append(batches, b)
			}
			b.tokens = append(b.tokens, t)
			b.weights = append(b.weights, weights[t][j])
		}
	}
	// The largest batches first, so that the sizes say which graph to use.
	sort.SliceStable(batches, func(a, b int) bool {
		if len(batches[a].tokens) != len(batches[b].tokens) {
			return len(batches[a].tokens) > len(batches[b].tokens)
		}
		return batches[a].expert < batches[b].expert
	})
	var sizes []string
	keys := make([]expertKey, len(batches))
	for j, b := range batches {
		sizes = append(sizes, strconv.Itoa(batchSize(len(b.tokens))))
		keys[j] = expertKey{i, b.expert}
	}
	key := strings.Join(sizes, ",")
	eg, ok := g.experts[key]
	if !ok {
		eg = m.buildExperts(g, batches)
		g.experts[key] = eg
	}
	ws, err := m.experts.ensure(keys)
	if err != nil {
		return err
	}
	acc := m.acc
	if err := g.xIn.Borrow(acc, lg.x.Y); err != nil {
		return err
	}
	for j, b := range batches {
		size := eg.ids[j].Shape[0]
		ids, wts := array.MakeAF32(size), array.MakeAF32(size, 1, 1)
		for k := range size {
			ids.V[k] = -1
			if k < len(b.tokens) {
				ids.V[k], wts.V[k] = float32(b.tokens[k]), b.weights[k]
			}
		}
		if err := eg.ids[j].Set(acc, ids); err != nil {
			return err
		}
		if err := eg.wts[j].Set(acc, wts); err != nil {
			return err
		}
		for p := range 3 {
			if err := eg.w[j][p].Borrow(acc, ws[j][p]); err != nil {
				return err
			}
		}
	}
	if err := eg.in.Infer(eg.out); err != nil {
		return err
	}
	for j := range batches {
		if err := acc.EmbeddingBackpropDjdw(eg.ids[j].Y, eg.out[j].Y, lg.sh.Y); err != nil {
			return err
		}
	}
	return nil
}

// buildExperts builds the graph to run experts on batches of these sizes.
func (m *Model) buildExperts(g *graphs, batches []*expertBatch) *expertGraph {
	c := m.Config
	eg := &expertGraph{in: autograd.NewInferrer(m.acc)}
	for _, b := range batches {
		size := batchSize(len(b.tokens))
		ids, wts := leaf(size), leaf(size, 1, 1)
		var w [3]*autograd.Value
		for p, shape := range m.experts.shapes {
			w[p] = leaf(shape...)
		}
		x := autograd.EmbeddingFrom(ids, g.xIn)
		h := autograd.Mul(autograd.Activate(act.SiLU, m.linear(x, w[0])), m.linear(x, w[1]))
		y := m.linear(h, w[2])
		y = autograd.Reshape(autograd.MatMul(wts, autograd.Reshape(y, size, 1, c.Width), matmul.Params{}), size, c.Width)
		eg.ids, eg.wts = append(eg.ids, ids), append(eg.wts, wts)
		eg.w, eg.out = append(eg.w, w), append(eg.out, y)
	}
	return eg
}

// write copies the keys and values of layer i's tokens, in g, into the
// cache, at m.pos, unless the graph did so itself.
//
// Graphs for one token do, with AddRows, which adds them into their cache
// rows, which are zero. That takes the rows as data: the position changes at
// every step, and wgpuops sets up a SliceInto for each start it's given, which
// would take longer than the step. (As in package qwen3.)
func (m *Model) write(g *graphs, i int) error {
	if g.inPlace {
		return nil
	}
	lg := g.layers[i]
	if err := m.acc.SliceInto(lg.k.Y, m.cache.k[i].Y, 2, m.pos, false); err != nil {
		return err
	}
	return m.acc.SliceInto(lg.v.Y, m.cache.v[i].Y, 2, m.pos, false)
}

// clearAfter zeroes the cache's positions from pos to m.written.
func (m *Model) clearAfter(pos int) error {
	if m.written <= pos {
		return nil
	}
	c := m.Config
	zeros, err := m.acc.Alloc(1, c.KVHeads, m.written-pos, c.HeadDim)
	if err != nil {
		return err
	}
	defer m.acc.Free(zeros)
	for _, t := range m.cache.values() {
		if err := m.acc.SliceInto(zeros, t.Y, 2, pos, false); err != nil {
			return err
		}
	}
	m.written = pos
	return nil
}

// reserve makes the cache hold at least n tokens, keeping its contents.
func (m *Model) reserve(n int) error {
	if m.cache != nil && m.cache.size >= n {
		return nil
	}
	size := 256
	for size < n {
		size *= 2
	}
	size = min(size, m.opts.MaxContext)
	c := m.Config
	kc := &kvCache{size: size, k: make([]*autograd.Value, c.Layers()), v: make([]*autograd.Value, c.Layers())}
	for i, full := range c.Full {
		if full {
			kc.k[i] = autograd.Zeros(1, c.KVHeads, size, c.HeadDim)
			kc.v[i] = autograd.Zeros(1, c.KVHeads, size, c.HeadDim)
		}
	}
	if err := autograd.AllocateValues(m.acc, kc.values()); err != nil {
		autograd.Release(kc.values()...)
		return fmt.Errorf("while allocating the key/value cache for %d tokens: %w", size, err)
	}
	if old := m.cache; old != nil {
		if m.pos > 0 {
			for i := range kc.k {
				if kc.k[i] == nil {
					continue
				}
				for _, kv := range [][2]*autograd.Value{{old.k[i], kc.k[i]}, {old.v[i], kc.v[i]}} {
					if err := m.acc.SliceInto(kv[0].Y, kv[1].Y, 2, 0, false); err != nil {
						autograd.Release(kc.values()...)
						return err
					}
				}
			}
		}
		for _, v := range old.values() {
			delete(m.shared, v)
		}
		autograd.Release(old.values()...)
		for size, g := range m.steps {
			m.release(nil, g.roots()...)
			g.close()
			delete(m.steps, size)
		}
	}
	for _, v := range kc.values() {
		m.shared[v] = true
	}
	m.cache = kc
	return nil
}

// embed looks up the tokens' embeddings, repeated for each residual stream,
// (len(tokens), Streams*Width).
func (m *Model) embed(tokens []int) (*array.AF32, error) {
	bits, dtype, err := m.file.View16(m.prefix + "embed_tokens.weight")
	if err != nil {
		return nil, err
	}
	convert := array.F16ToF32
	if dtype == "BF16" {
		convert = array.BF16ToF32
	}
	c := m.Config
	w := c.Width
	x := array.MakeAF32(len(tokens), c.mixed())
	for i, id := range tokens {
		row := x.V[i*c.mixed() : (i+1)*c.mixed()]
		convert(row[:w], bits[id*w:(id+1)*w])
		for s := 1; s < c.Streams; s++ {
			copy(row[s*w:(s+1)*w], row[:w])
		}
	}
	return x, nil
}

// Close releases everything the model holds on the accelerator, and unmaps
// the checkpoint.
func (m *Model) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.file == nil {
		return
	}
	for _, g := range m.steps {
		m.release(nil, g.roots()...)
		g.close()
	}
	if m.experts != nil {
		m.experts.reset()
	}
	var vs []*autograd.Value
	for v := range m.shared {
		vs = append(vs, v)
	}
	autograd.Release(vs...)
	m.steps, m.cache, m.tokens, m.pos, m.written, m.slots = nil, nil, nil, 0, 0, nil
	m.layers, m.head, m.shared = nil, nil, nil
	m.file.Close()
	m.file = nil
}
