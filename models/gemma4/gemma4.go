// Package gemma4 runs Gemma 4 language models (google/gemma-4-12B-it): it
// predicts the next token, keeping the keys and values of the tokens before
// it in a cache.  The weights are read from the model's BF16 checkpoint and
// stored in F8_E4M3, with a scale per row, so that the 12B model fits in 16
// GB.
//
// A Gemma 4 layer is a Gemma 2-style "sandwich": RMSNorms before and after
// attention and the feed-forward network, each added into the residual,
// which is then scaled by the layer's scalar.  Most layers attend to the last
// Window tokens (sliding attention); every sixth attends to all of them
// (full, or global, attention), with larger heads, one key head whose keys
// are also the values, and RoPE on only a quarter of each head.  Queries,
// keys and values are RMS-normalized per head, so attention scores aren't
// scaled.  The logits are soft-capped.
package gemma4

import (
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/gguf"
	"github.com/ahmedtd/ml/toolbox/matmul"
)

// Options are choices about how a model runs, as opposed to its Config.
type Options struct {
	// Layers runs only the first Layers layers, all if 0.  For tests: the
	// logits of a truncated model mean nothing.
	Layers int
	// Projector is the GGUF file of LoadGGUF's vision projector, with
	// which the model can see images (as Ollama stores it with the model,
	// "mmproj"), or "" for none.
	Projector string
	// MaxContext is the most tokens that Append can hold, 8192 if 0.  The
	// global layers keep the keys and values of all of them: 32 KiB per
	// token for the 12B model.  The sliding layers keep Window+256
	// positions: 840 MiB for the 12B model.
	MaxContext int
	// FP32 runs prompts (and images) in float32 even on an accelerator with
	// fast bf16 matrix hardware, where Append otherwise rounds their
	// products' operands to bf16 (see llm.PromptBF16).
	FP32 bool
}

// layer is one layer's weights.  The linear weights are F8_E4M3, or a GGUF
// file's block-quantized format, in PyTorch's (out, in) layout, with no
// biases, and each has a scale per output feature: see linear.
type layer struct {
	global                                  bool
	inNorm, postAttnNorm, preFF, postFFNorm *autograd.Value // (Width)
	q, k, v, o                              matrix          // v is zero for a global layer with KEqV
	qNorm, kNorm                            *autograd.Value // (HeadDim)
	gate, up, down                          matrix
	scalar                                  *autograd.Value // (Width), all the layer's scalar
}

// matrix is a weight w (out, in) in F8_E4M3, or block-quantized, and its row
// scales (out).
// matrix is a weight, and the scales of its rows' products, which are nil
// if they're all 1.
type matrix struct{ w, scale *autograd.Value }

func (m matrix) values() []*autograd.Value {
	if m.w == nil {
		return nil
	}
	if m.scale == nil {
		return []*autograd.Value{m.w}
	}
	return []*autograd.Value{m.w, m.scale}
}

func (l *layer) values() []*autograd.Value {
	vs := []*autograd.Value{l.inNorm, l.postAttnNorm, l.preFF, l.postFFNorm, l.qNorm, l.kNorm, l.scalar}
	for _, m := range []matrix{l.q, l.k, l.v, l.o, l.gate, l.up, l.down} {
		vs = append(vs, m.values()...)
	}
	return vs
}

// Model runs a Gemma 4 model on an accelerator, which holds its weights.  The
// token embeddings are looked up in the memory-mapped checkpoint, since each
// step uses few of them; they're also on the accelerator, as the output
// layer.
//
// A model holds one context, the tokens given to Append so far.  It's safe
// for concurrent use; calls are serialized.
type Model struct {
	Config Config

	// isContext is whether NewContext made it, so that it only owns its
	// context.  It shares the fields up to in with the model it's of.
	isContext bool

	mu     *sync.Mutex
	acc    toolbox.Accelerator
	w      weights // nil once closed
	opts   Options
	layers []layer
	norm   *autograd.Value // (Width)
	out    matrix          // (VocabSize, Width), its scales divided by Softcap
	vision *vision         // nil if the model can't see images
	// zeros are the linear layers' biases, by size, shared by the graphs:
	// autograd.Linear would make new ones for each graph, which would stay
	// on the accelerator.
	zeros map[int]*autograd.Value

	// chunk is the most tokens that run through the model at once, so
	// that their attention scores fit in memory; tests make it small.
	chunk int
	// in runs the graphs for one token, keeping their tensors between
	// tokens.
	in *autograd.Inferrer
	// steps are the graphs for one token after others, by global cache
	// size.
	steps map[int]*graph
	cache *kvCache // nil until the first Append
	// tokens are the context.
	tokens []int
	// images are the images in the context, in order, with the embeddings
	// of their tokens.
	images []placedImage
	// ran counts the tokens run through the model, for tests.
	ran int
	pos int // tokens in the context
	// written is how many positions of the global caches may hold keys
	// and values: at least pos, and more after Truncate.  Those after it
	// are zero, as are the sliding caches' slots after written-base.
	written int
	// base is the position in slot 0 of the sliding caches.
	base int
	// slots are the cache rows of a token's keys and values, (1, KVHeads,
	// 1) for each kind of layer, for writing them; see write.
	slotsSliding, slotsGlobal *autograd.Value
}

const prefix = "model.language_model."

// Load reads a Gemma 4 model from a directory with HF's config.json and
// model.safetensors (or shards of it: see array.MapCheckpoint), as
// google/gemma-4-12B-it has them, and uploads its weights to acc.  The
// checkpoint's matrices must be BF16; they're converted to F8_E4M3 with a
// scale per row (see array.QuantizeF8E4M3Rows).  The computation is in
// float32.
func Load(acc toolbox.Accelerator, dir string, opts Options) (*Model, error) {
	cfg, err := LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	vcfg, err := loadVisionConfig(dir)
	if err != nil {
		return nil, err
	}
	file, err := array.MapCheckpoint(dir)
	if err != nil {
		return nil, err
	}
	m, err := load(acc, cfg, safetensors{file}, opts)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	if vcfg != nil {
		read := func(name string) ([]float32, []int, error) {
			a, err := file.ReadAF32(name)
			if err != nil {
				return nil, nil, err
			}
			return a.V, a.Shape, nil
		}
		if m.vision, err = loadVision(acc, vcfg, cfg.Width, read, hfVisionNames); err != nil {
			m.Close()
			return nil, fmt.Errorf("%s: %w", dir, err)
		}
	}
	return m, nil
}

// LoadGGUF reads a Gemma 4 model from a GGUF file, as llama.cpp converts
// them and Ollama stores them, and uploads its weights to acc.  The weights
// may be quantized (F32, F16, BF16, Q8_0, Q4_K and Q6_K are supported).
// Matrices in Q8_0, Q4_K and Q6_K stay so on the accelerator, which decodes
// them as it reads them.  The rest are dequantized, rounded to BF16 and
// converted to F8_E4M3 as Load's are, as are the global layers' output
// projections, whose columns are reordered (see load), which would split
// their blocks.
func LoadGGUF(acc toolbox.Accelerator, path string, opts Options) (*Model, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := ggufConfig(f)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	tokens, _ := f.KV["tokenizer.ggml.tokens"].([]string)
	m, err := load(acc, cfg, ggufWeights{f}, opts)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if opts.Projector != "" {
		if m.vision, err = ggufVision(acc, opts.Projector, cfg.Width, tokens); err != nil {
			m.Close()
			return nil, err
		}
	}
	return m, nil
}

// load makes a model of the weights, which it closes if it fails.
func load(acc toolbox.Accelerator, cfg Config, w weights, opts Options) (*Model, error) {
	if opts.Layers > 0 && opts.Layers < cfg.Layers() {
		cfg.Global = cfg.Global[:opts.Layers]
	}
	if opts.MaxContext == 0 {
		opts.MaxContext = 8192
	}
	m := &Model{
		Config: cfg, mu: &sync.Mutex{}, acc: acc, w: w, opts: opts, chunk: 256,
		in: autograd.NewInferrer(acc), steps: map[int]*graph{}, zeros: map[int]*autograd.Value{},
	}
	if err := m.load(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// NewContext returns a Model with the same weights, and an empty context of its
// own.  It has to be closed before m is.
func (m *Model) NewContext() llm.Context {
	m.mu.Lock()
	defer m.mu.Unlock()
	return &Model{
		isContext: true,
		Config:    m.Config, mu: m.mu, acc: m.acc, w: m.w, opts: m.opts, layers: m.layers, norm: m.norm, out: m.out,
		vision: m.vision, zeros: m.zeros, chunk: m.chunk, in: m.in,
		steps: map[int]*graph{},
	}
}

const embedding = prefix + "embed_tokens.weight"

func (m *Model) load() error {
	cfg := m.Config
	l := loader{w: m.w}
	l.check(embedding, cfg.VocabSize, cfg.Width)
	for i, global := range cfg.Global {
		a := cfg.attention(global)
		p := fmt.Sprintf("%slayers.%d.", prefix, i)
		inner := cfg.Heads * a.HeadDim
		kv := a.KVHeads * a.HeadDim
		ly := layer{
			global:       global,
			inNorm:       l.vector(p+"input_layernorm.weight", cfg.Width),
			postAttnNorm: l.vector(p+"post_attention_layernorm.weight", cfg.Width),
			preFF:        l.vector(p+"pre_feedforward_layernorm.weight", cfg.Width),
			postFFNorm:   l.vector(p+"post_feedforward_layernorm.weight", cfg.Width),
			q:            l.matrix(p+"self_attn.q_proj.weight", cfg.Heads*a.HeadDim, cfg.Width, ropeRows(cfg.Heads, a.HeadDim), nil, 1),
			k:            l.matrix(p+"self_attn.k_proj.weight", kv, cfg.Width, ropeRows(a.KVHeads, a.HeadDim), nil, 1),
			qNorm:        l.ropeVector(p+"self_attn.q_norm.weight", a.HeadDim),
			kNorm:        l.ropeVector(p+"self_attn.k_norm.weight", a.HeadDim),
			gate:         l.matrix(p+"mlp.gate_proj.weight", cfg.FF, cfg.Width, nil, nil, 1),
			up:           l.matrix(p+"mlp.up_proj.weight", cfg.FF, cfg.Width, nil, nil, 1),
			down:         l.matrix(p+"mlp.down_proj.weight", cfg.Width, cfg.FF, nil, nil, 1),
		}
		if global && cfg.KEqV {
			// The values are the keys' projection, whose rows are in RoPE
			// order, so the output projection's columns are put in it too.
			ly.o = l.matrix(p+"self_attn.o_proj.weight", cfg.Width, inner, nil, ropeRows(cfg.Heads, a.HeadDim), 1)
		} else {
			ly.v = l.matrix(p+"self_attn.v_proj.weight", kv, cfg.Width, nil, nil, 1)
			ly.o = l.matrix(p+"self_attn.o_proj.weight", cfg.Width, inner, nil, nil, 1)
		}
		if s := l.vector(p+"layer_scalar", 1); s != nil {
			v := s.Init.V[0]
			full := array.MakeAF32(cfg.Width)
			for j := range full.V {
				full.V[j] = v
			}
			ly.scalar = autograd.Concrete(full)
		}
		if l.err != nil {
			return l.err
		}
		if err := m.upload(ly.values()); err != nil {
			return err
		}
		m.layers = append(m.layers, ly)
	}
	m.norm = l.vector(prefix+"norm.weight", cfg.Width)
	// The logits are divided by Softcap before the tanh: that's done by
	// the output layer's scales.
	softcap := cfg.Softcap
	if softcap == 0 {
		softcap = 1
	}
	m.out = l.matrix(embedding, cfg.VocabSize, cfg.Width, nil, nil, 1/softcap)
	if _, err := m.w.shape("lm_head.weight"); err == nil && l.err == nil {
		l.err = fmt.Errorf("the checkpoint has a separate lm_head.weight, which isn't supported")
	}
	if l.err != nil {
		return l.err
	}
	return m.upload(append(m.out.values(), m.norm))
}

// upload puts values on the accelerator, and drops their host copies.
func (m *Model) upload(vs []*autograd.Value) error {
	if err := autograd.AllocateValues(m.acc, vs); err != nil {
		return fmt.Errorf("while uploading weights: %w", err)
	}
	for _, v := range vs {
		if err := v.DropInit(); err != nil {
			return err
		}
	}
	return nil
}

func (m *Model) parameters() []*autograd.Value {
	var ps []*autograd.Value
	for i := range m.layers {
		ps = append(ps, m.layers[i].values()...)
	}
	if m.norm != nil {
		ps = append(ps, m.norm)
	}
	for _, z := range m.zeros {
		ps = append(ps, z)
	}
	if m.vision != nil {
		ps = append(ps, m.vision.values()...)
	}
	return append(ps, m.out.values()...)
}

// loader reads tensors, remembering the first error.
type loader struct {
	w   weights
	err error
}

func (l *loader) check(name string, shape ...int) bool {
	if l.err != nil {
		return false
	}
	got, err := l.w.shape(name)
	switch {
	case err != nil:
		l.err = err
	case !slices.Equal(got, shape):
		l.err = fmt.Errorf("tensor %q has shape %v, want %v", name, got, shape)
	}
	return l.err == nil
}

func (l *loader) vector(name string, n int) *autograd.Value {
	if !l.check(name, n) {
		return nil
	}
	v, err := l.w.vector(name)
	if err != nil {
		l.err = err
		return nil
	}
	return autograd.Concrete(&array.AF32{Shape: []int{n}, V: v})
}

// matrix reads a (out, in) weight, reordering its rows and columns if rows
// and cols aren't nil (row i of the result is row rows[i] of the weight),
// and converts it to F8_E4M3 with row scales, which are multiplied by
// scale.
func (l *loader) matrix(name string, out, in int, rows, cols []int, scale float32) matrix {
	if !l.check(name, out, in) {
		return matrix{}
	}
	if cols == nil {
		if m, ok := l.quantized(name, out, in, rows, scale); ok {
			return m
		}
	}
	if rows == nil && cols == nil {
		return l.chunked(name, out, in, scale)
	}
	bits, err := l.w.rows(name, 0, out)
	if err != nil {
		l.err = err
		return matrix{}
	}
	perm := make([]uint16, len(bits))
	for i := range out {
		src := i
		if rows != nil {
			src = rows[i]
		}
		row, dst := bits[src*in:(src+1)*in], perm[i*in:(i+1)*in]
		if cols == nil {
			copy(dst, row)
			continue
		}
		for j, c := range cols {
			dst[j] = row[c]
		}
	}
	q, s := array.QuantizeF8E4M3Rows(perm, out, in)
	for i := range s {
		s[i] *= scale
	}
	return matrix{
		w:     autograd.Concrete8(q, out, in),
		scale: autograd.Concrete(&array.AF32{Shape: []int{out}, V: s}),
	}
}

// quantized is matrix for a matrix that the weights hold in a block-quantized
// format, which it keeps, reordering only its rows, whose blocks are whole.
// Its scales are all scale, so nil if that's 1.  It returns false if the
// matrix isn't block-quantized.
func (l *loader) quantized(name string, out, in int, rows []int, scale float32) (matrix, bool) {
	dtype, b, ok := l.w.quantized(name)
	if !ok {
		return matrix{}, false
	}
	if rows != nil {
		perm := make([]byte, len(b))
		n := len(b) / out
		for i, r := range rows {
			copy(perm[i*n:(i+1)*n], b[r*n:(r+1)*n])
		}
		b = perm
	}
	w := autograd.ConcreteQuant(dtype, b, out, in)
	if scale == 1 {
		// Multiplying by 1 would cost a dispatch per product.
		return matrix{w: w}, true
	}
	s := array.MakeAF32(out)
	for i := range s.V {
		s.V[i] = scale
	}
	return matrix{w: w, scale: autograd.Concrete(s)}, true
}

// chunked is matrix for a matrix whose rows and columns stay in order,
// reading it a few rows at a time, so that a quantized checkpoint's largest
// matrix (the embedding) isn't all dequantized at once.
func (l *loader) chunked(name string, out, in int, scale float32) matrix {
	const chunk = 8192
	q := make([]uint8, 0, out*in)
	s := make([]float32, 0, out)
	for i := 0; i < out; i += chunk {
		n := min(chunk, out-i)
		bits, err := l.w.rows(name, i, n)
		if err != nil {
			l.err = err
			return matrix{}
		}
		cq, cs := array.QuantizeF8E4M3Rows(bits, n, in)
		q, s = append(q, cq...), append(s, cs...)
	}
	for i := range s {
		s[i] *= scale
	}
	return matrix{
		w:     autograd.Concrete8(q, out, in),
		scale: autograd.Concrete(&array.AF32{Shape: []int{out}, V: s}),
	}
}

// Gemma's RoPE, like Qwen's, rotates features j and j + HeadDim/2 of each
// head together, and Rope adjacent ones.  So the rows of the query and key
// weights, and their norms' weights, are reordered as they're loaded, putting
// feature j + HeadDim/2 after feature j: queries and keys come out ready for
// Rope.  Attention only uses dot products of queries with keys, which the
// order doesn't change.

// ropeOrder returns the old index of each feature of a head, in the new
// order: 0, HeadDim/2, 1, HeadDim/2+1, ...
func ropeOrder(headDim int) []int {
	order := make([]int, headDim)
	for j := range headDim / 2 {
		order[2*j], order[2*j+1] = j, j+headDim/2
	}
	return order
}

// ropeRows is ropeOrder for each of heads heads.
func ropeRows(heads, headDim int) []int {
	var rows []int
	for h := range heads {
		for _, j := range ropeOrder(headDim) {
			rows = append(rows, h*headDim+j)
		}
	}
	return rows
}

// ropeVector is vector for a query or key norm's weight, (headDim), in RoPE
// order.
func (l *loader) ropeVector(name string, headDim int) *autograd.Value {
	v := l.vector(name, headDim)
	if v == nil {
		return nil
	}
	old := v.Init.V
	v.Init.V = make([]float32, headDim)
	for j, o := range ropeOrder(headDim) {
		v.Init.V[j] = old[o]
	}
	return v
}

// kvCache holds the keys and values of the tokens in the context, for each
// layer: (1, KVHeads, size, HeadDim), with the keys after RoPE.  A global
// layer's cache has positions 0 to size-1.  A sliding layer's has
// slidingSize slots, slot s holding position Model.base+s.
type kvCache struct {
	size        int // of the global layers' caches
	slidingSize int
	k, v        []*autograd.Value
}

func (c *kvCache) values() []*autograd.Value { return append(slices.Clone(c.k), c.v...) }

// slidingSize is the most positions that the sliding layers' caches hold: the
// window, and room for a chunk of new tokens.  When they're full,
// the oldest chunk is dropped (see shift), which is then outside the window
// of the tokens to come.  Until then, they grow with the global layers', since
// attention reads the whole cache.
func (m *Model) slidingSize() int { return m.Config.Window + m.span() }

// span is the most tokens that run through the model at once: a chunk, or
// an image, which mustn't be split, since its tokens attend to each other.
func (m *Model) span() int {
	if m.vision != nil {
		return max(m.chunk, m.vision.cfg.MaxTokens)
	}
	return m.chunk
}

// graph is the model applied to n tokens that follow others in the context,
// whose keys and values are in a kvCache whose global caches have the given
// size (0 for no cache).
type graph struct {
	n, cache int

	// embeddings are the tokens', (1, n, Width).
	embeddings *autograd.Value
	// The rotations of the tokens' positions, (n, HeadDim/2), for each
	// kind of layer.
	cosSliding, sinSliding, cosGlobal, sinGlobal *autograd.Value
	// The masks hide keys from queries, (G*n, keys) with G =
	// Heads/KVHeads: see build.
	maskSliding, maskGlobal *autograd.Value
	// k[i] and v[i] are layer i's keys and values of the tokens, (1,
	// KVHeads, n, HeadDim), to add to the cache, unless inPlace.
	k, v []*autograd.Value
	// inPlace is whether the graph adds its token's keys and values to the
	// cache itself, and attends to them there, rather than to a copy of the
	// cache with them at the end.  Graphs for one token do.
	inPlace bool
	// logits are the scores of the token after the last one, divided by
	// Softcap and passed through tanh if there's a Softcap, (1, 1,
	// VocabSize).
	logits *autograd.Value
}

// owned are the graph's values that aren't shared with other graphs.
func (g *graph) owned() []*autograd.Value {
	return slices.Concat([]*autograd.Value{g.embeddings, g.cosSliding, g.sinSliding, g.cosGlobal, g.sinGlobal,
		g.maskSliding, g.maskGlobal, g.logits}, g.k, g.v)
}

// build makes the graph for n tokens after those in cache c (none if nil).
//
// Grouped-query attention: each key head serves G = Heads/KVHeads query
// heads, query head h using key head h/G.  Rather than repeating the keys and
// values for each query head, the queries that share a key head are stacked:
// attention runs over KVHeads heads, with G*n queries each, query t*G+j
// being token t's query head (key head)*G+j.
func (m *Model) build(n int, c *kvCache) *graph {
	cfg := m.Config
	cache, sliding := 0, 0
	if c != nil {
		cache, sliding = c.size, c.slidingSize
	}
	gs := cfg.Heads / cfg.Sliding.KVHeads
	gg := cfg.Heads / cfg.Full.KVHeads
	inPlace := n == 1 && c != nil
	extra := n // keys after the cache's
	if inPlace {
		extra = 0
		if m.slotsSliding == nil {
			m.slotsSliding = autograd.Zeros(1, cfg.Sliding.KVHeads, 1)
			m.slotsGlobal = autograd.Zeros(1, cfg.Full.KVHeads, 1)
		}
	}
	g := &graph{
		inPlace:     inPlace,
		n:           n,
		cache:       cache,
		embeddings:  autograd.Zeros(1, n, cfg.Width),
		cosSliding:  autograd.Zeros(n, cfg.Sliding.HeadDim/2),
		sinSliding:  autograd.Zeros(n, cfg.Sliding.HeadDim/2),
		cosGlobal:   autograd.Zeros(n, cfg.Full.HeadDim/2),
		sinGlobal:   autograd.Zeros(n, cfg.Full.HeadDim/2),
		maskSliding: autograd.Zeros(gs*n, sliding+extra),
		maskGlobal:  autograd.Zeros(gg*n, cache+extra),
	}

	norm := func(x, w *autograd.Value) *autograd.Value { return autograd.RMSNorm(x, w, cfg.Eps) }
	linear := func(x *autograd.Value, w matrix) *autograd.Value {
		out := w.w.Shape[0]
		b, ok := m.zeros[out]
		if !ok {
			b = autograd.Concrete(array.MakeAF32(out))
			m.zeros[out] = b
		}
		y := autograd.Linear(x, w.w, b)
		if w.scale == nil {
			return y
		}
		return autograd.Mul(y, w.scale)
	}
	// With one token, these permutes are reshapes.
	byHead := func(x *autograd.Value) *autograd.Value { // (1, n, KVHeads, HeadDim) to (1, KVHeads, n, HeadDim)
		return autograd.Permute(x, 0, 2, 1, 3)
	}
	x := g.embeddings
	for i, l := range m.layers {
		a := cfg.attention(l.global)
		G, dh := cfg.Heads/a.KVHeads, a.HeadDim
		cos, sin, mask, slots := g.cosSliding, g.sinSliding, g.maskSliding, m.slotsSliding
		if l.global {
			cos, sin, mask, slots = g.cosGlobal, g.sinGlobal, g.maskGlobal, m.slotsGlobal
		}

		h := norm(x, l.inNorm)
		// The queries, stacked: (1, KVHeads, n*G, HeadDim).
		q := autograd.Reshape(linear(h, l.q), 1, n, cfg.Heads, dh)
		q = autograd.Reshape(autograd.Rope(norm(q, l.qNorm), cos, sin), 1, n, a.KVHeads, G, dh)
		q = autograd.Reshape(autograd.Permute(q, 0, 2, 1, 3, 4), 1, a.KVHeads, n*G, dh)
		kp := autograd.Reshape(linear(h, l.k), 1, n, a.KVHeads, dh)
		k := byHead(autograd.Rope(norm(kp, l.kNorm), cos, sin))
		vp := kp
		if l.v.w != nil {
			vp = autograd.Reshape(linear(h, l.v), 1, n, a.KVHeads, dh)
		}
		v := byHead(autograd.Normalize(vp, cfg.Eps, false))
		if inPlace {
			k, v = autograd.AddRows(c.k[i], slots, k), autograd.AddRows(c.v[i], slots, v)
		} else {
			g.k, g.v = append(g.k, k), append(g.v, v)
		}
		if c != nil && !inPlace {
			k, v = autograd.Concat(2, c.k[i], k), autograd.Concat(2, c.v[i], v)
		}
		scores := autograd.MatMul(q, k, matmul.Params{TransB: true, Scale: 1})
		att := autograd.MatMul(autograd.Softmax(autograd.Add(scores, mask)), v, matmul.Params{})
		// (1, KVHeads, n, G, HeadDim) to (1, n, Heads*HeadDim).
		att = autograd.Permute(autograd.Reshape(att, 1, a.KVHeads, n, G, dh), 0, 2, 1, 3, 4)
		x = autograd.Add(x, norm(linear(autograd.Reshape(att, 1, n, cfg.Heads*dh), l.o), l.postAttnNorm))

		h = norm(x, l.preFF)
		gated := autograd.Mul(autograd.Activate(act.GELUTanh, linear(h, l.gate)), linear(h, l.up))
		x = autograd.Mul(autograd.Add(x, norm(linear(gated, l.down), l.postFFNorm)), l.scalar)
	}
	if n > 1 {
		x = autograd.Slice(x, 1, n-1, 1)
	}
	g.logits = linear(norm(x, m.norm), m.out)
	if cfg.Softcap != 0 {
		g.logits = autograd.Activate(act.Tanh, g.logits)
	}
	return g
}

// set uploads the graph's inputs for tokens at positions from pos up.
func (m *Model) set(g *graph, tokens []int, pos int) error {
	if len(tokens) != g.n {
		panic(fmt.Sprintf("gemma4: %d tokens for a graph of %d", len(tokens), g.n))
	}
	cfg := m.Config
	x, err := m.embed(tokens, pos)
	if err != nil {
		return err
	}
	cosS, sinS := ropeTables(cfg.Sliding, pos, g.n)
	cosG, sinG := ropeTables(cfg.Full, pos, g.n)
	slots := 0
	if g.cache > 0 {
		slots = m.cache.slidingSize
	}
	blocks := make([]int, g.n)
	for t := range blocks {
		blocks[t] = m.imageAt(pos + t)
	}
	maskS := slidingMask(cfg.Heads/cfg.Sliding.KVHeads, g.n, slots, m.base, pos, cfg.Window, blocks, g.inPlace)
	maskG := globalMask(cfg.Heads/cfg.Full.KVHeads, g.n, g.cache, pos, g.inPlace)
	for _, in := range []struct {
		v *autograd.Value
		a *array.AF32
	}{
		{g.embeddings, x}, {g.cosSliding, cosS}, {g.sinSliding, sinS}, {g.cosGlobal, cosG}, {g.sinGlobal, sinG},
		{g.maskSliding, maskS}, {g.maskGlobal, maskG},
	} {
		if err := in.v.Set(m.acc, in.a); err != nil {
			return err
		}
	}
	if !g.inPlace {
		return nil
	}
	// The rows of the caches, seen as (KVHeads*size, HeadDim).
	for _, s := range []struct {
		v          *autograd.Value
		size, slot int
	}{{m.slotsSliding, m.cache.slidingSize, pos - m.base}, {m.slotsGlobal, m.cache.size, pos}} {
		a := array.MakeAF32(s.v.Shape...)
		for h := range a.V {
			a.V[h] = float32(h*s.size + s.slot)
		}
		if err := s.v.Set(m.acc, a); err != nil {
			return err
		}
	}
	return nil
}

// globalMask returns the attention mask of a global layer: query t*G+j, of
// the token at position pos+t, sees the cached keys before pos, and the
// graph's tokens up to itself.  Those follow the cached keys, or, if inPlace,
// are among them.
func globalMask(G, n, cache, pos int, inPlace bool) *array.AF32 {
	keys, end := cache+n, pos // end is the end of the cached keys
	if inPlace {
		keys, end = cache, pos+n
	}
	out := array.MakeAF32(G*n, keys)
	for t := range n {
		row := out.V[t*G*keys : (t*G+1)*keys]
		for j := range row {
			if j < cache && (j >= end || j > pos+t) || j >= cache && j-cache > t {
				row[j] = autograd.MaskedScore
			}
		}
		for i := 1; i < G; i++ {
			copy(out.V[(t*G+i)*keys:], row)
		}
	}
	return out
}

// slidingMask returns the attention mask of a sliding layer, whose cache
// has slots slots, slot s holding position base+s: the token at position
// pos+t sees the keys of positions before it, back to window-1 before it,
// and those of the other tokens of its image.  blocks[t] is the index of
// the image of the token at pos+t, or -1; an image is never split between
// the cache and the tokens.  The tokens' keys follow the cached ones, or, if
// inPlace, which is for one token, are among them.
func slidingMask(G, n, slots, base, pos, window int, blocks []int, inPlace bool) *array.AF32 {
	keys, end := slots+n, pos // end is the end of the cached positions
	if inPlace {
		keys, end = slots, pos+n
	}
	out := array.MakeAF32(G*n, keys)
	for t := range n {
		q := pos + t
		row := out.V[t*G*keys : (t*G+1)*keys]
		for j := range row {
			k := base + j // a cached key's position
			if j >= slots {
				k = pos + j - slots
			}
			if k > q || q-k >= window || j < slots && k >= end {
				row[j] = autograd.MaskedScore
			}
			if j >= slots && blocks[t] >= 0 && blocks[j-slots] == blocks[t] {
				row[j] = 0
			}
		}
		for i := 1; i < G; i++ {
			copy(out.V[(t*G+i)*keys:], row)
		}
	}
	return out
}

// ropeTables returns the cosines and sines of the rotation angles of
// positions pos to pos+n-1, (n, HeadDim/2): p * theta^(-2j/HeadDim) for the
// rotated pairs, 0 for the rest, rounded to float32 at each step as PyTorch
// does.
func ropeTables(a Attention, pos, n int) (cos, sin *array.AF32) {
	half := a.HeadDim / 2
	cos, sin = array.MakeAF32(n, half), array.MakeAF32(n, half)
	for j := range half {
		var freq float32
		if j < a.Rotated {
			freq = 1 / float32(math.Pow(a.Theta, float64(float32(2*j)/float32(a.HeadDim))))
		}
		for t := range n {
			x := float64(freq * float32(pos+t))
			cos.V[t*half+j], sin.V[t*half+j] = float32(math.Cos(x)), float32(math.Sin(x))
		}
	}
	return cos, sin
}

// placedImage is an image in the context: the embeddings of its tokens,
// (n, Width), from position pos.
type placedImage struct {
	pos, n int
	emb    []float32
}

// imageAt returns the index in m.images of the image whose tokens include
// position p, or -1.
func (m *Model) imageAt(p int) int {
	for i, img := range m.images {
		if p >= img.pos && p < img.pos+img.n {
			return i
		}
	}
	return -1
}

// Vision returns the shape of the model's image input, or nil if it can't
// see images.
func (m *Model) Vision() *VisionConfig {
	if m.vision == nil {
		return nil
	}
	return m.vision.cfg
}

// Append adds tokens to the context, and returns the scores (logits) of the
// token that follows them, (VocabSize).
//
// The keys and values of the tokens are cached, so each token is only run
// through the model once.  The global layers' caches grow in steps, each
// twice the size of the last, to Options.MaxContext tokens.  Many tokens are
// run in chunks, so that their attention scores fit in memory.
func (m *Model) Append(tokens []int) ([]float32, error) {
	return m.AppendImages(tokens, nil)
}

// AppendImages is Append for tokens with images among them: each run of
// ImageToken in tokens is the tokens of the next of images, which are
// *Images from PrepareImage.
func (m *Model) AppendImages(tokens []int, images []llm.PreparedImage) ([]float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.check(tokens); err != nil {
		return nil, err
	}
	if m.pos+len(tokens) > m.opts.MaxContext {
		return nil, fmt.Errorf("gemma4: %d more tokens would exceed the context of %d (with %d already)", len(tokens), m.opts.MaxContext, m.pos)
	}
	for _, id := range tokens {
		if id < 0 || id >= m.Config.VocabSize {
			return nil, fmt.Errorf("gemma4: token %d is not in the vocabulary", id)
		}
	}
	placed, err := m.placeImages(tokens, images)
	if err != nil {
		return nil, err
	}
	m.images = append(m.images, placed...)
	if err := m.rewind(); err != nil {
		return nil, err
	}
	// rewind may have moved back to replay tokens of the context.
	tokens = slices.Concat(m.tokens[m.pos:], tokens)
	defer llm.PromptBF16(m.acc, len(tokens), m.opts.FP32)()
	m.tokens = m.tokens[:m.pos]
	if err := m.clearAfter(m.pos); err != nil {
		return nil, err
	}
	var logits []float32
	for len(tokens) > 0 {
		n := min(len(tokens), llm.PromptChunk(m.chunk, m.Config.Heads, m.cacheSize(min(m.pos+len(tokens), m.pos+m.chunk))))
		// An image is run whole: the chunk ends before it, or takes all
		// of it.
		if i := m.imageAt(m.pos + n - 1); i >= 0 {
			if img := m.images[i]; img.pos+img.n > m.pos+n {
				if img.pos > m.pos {
					n = img.pos - m.pos
				} else {
					n = img.pos + img.n - m.pos
				}
			}
		}
		if m.cache != nil {
			// The sliding caches have room for n more tokens, but
			// for the image ending the chunk, if any, only after
			// shift, and for others, at least one.
			free := m.slidingSize() - (m.pos - m.base)
			whole := m.imageAt(m.pos+n-1) >= 0
			if free == 0 || free < n && whole {
				if err := m.shift(); err != nil {
					return nil, err
				}
				free = m.slidingSize() - (m.pos - m.base)
			}
			if free < n && whole {
				return nil, fmt.Errorf("gemma4: an image of %d tokens doesn't fit in the sliding caches", n)
			}
			n = min(n, free)
		}
		var err error
		if logits, err = m.append(tokens[:n]); err != nil {
			return nil, err
		}
		tokens = tokens[n:]
	}
	softcap := m.Config.Softcap
	if softcap == 0 {
		softcap = 1
	}
	for i := range logits {
		logits[i] *= softcap
	}
	return logits, nil
}

// placeImages checks that the runs of ImageToken in tokens, which follow
// the context, are images' tokens, and returns the images, placed, with
// their embeddings.
func (m *Model) placeImages(tokens []int, images []llm.PreparedImage) ([]placedImage, error) {
	var placed []placedImage
	if m.vision == nil {
		if len(images) > 0 {
			return nil, fmt.Errorf("gemma4: the model can't see images")
		}
		return nil, nil
	}
	id := m.vision.cfg.ImageToken
	for i := 0; i < len(tokens); i++ {
		if tokens[i] != id {
			continue
		}
		j := i
		for j < len(tokens) && tokens[j] == id {
			j++
		}
		k := len(placed)
		if k == len(images) {
			return nil, fmt.Errorf("gemma4: %d tokens of an image, but no image", j-i)
		}
		img, ok := images[k].(*Image)
		if !ok {
			return nil, fmt.Errorf("gemma4: image %d is a %T, not from PrepareImage", k, images[k])
		}
		if n := img.Rows * img.Cols; n != j-i {
			return nil, fmt.Errorf("gemma4: image %d has %d tokens, but its run has %d", k, n, j-i)
		}
		emb, err := m.embedImage(img)
		if err != nil {
			return nil, err
		}
		placed = append(placed, placedImage{pos: m.pos + i, n: j - i, emb: emb.V})
		i = j
	}
	if len(placed) != len(images) {
		return nil, fmt.Errorf("gemma4: %d images, but tokens for %d", len(images), len(placed))
	}
	return placed, nil
}

func (m *Model) check(tokens []int) error {
	if m.w == nil {
		return fmt.Errorf("gemma4: the model is closed")
	}
	if len(tokens) == 0 {
		return fmt.Errorf("gemma4: no tokens")
	}
	return nil
}

// rewind makes sure that the sliding caches hold the window before m.pos,
// which they might not after Truncate.  If they don't, it moves m.pos back
// to 0, keeping m.tokens, so that Append runs the whole context again.
// Replaying only the window wouldn't do: a sliding layer's keys at a position
// depend on the window before it in every layer below, so on all of the
// tokens before it.
func (m *Model) rewind() error {
	if m.cache == nil || max(0, m.pos-(m.Config.Window-1)) >= m.base {
		return nil
	}
	for i, l := range m.layers {
		if l.global {
			continue
		}
		for _, t := range []*autograd.Value{m.cache.k[i], m.cache.v[i]} {
			if err := m.acc.Zero(t.Y); err != nil {
				return err
			}
		}
	}
	m.pos, m.base = 0, 0
	return nil
}

func (m *Model) append(tokens []int) ([]float32, error) {
	n := len(tokens)
	if err := m.reserve(m.pos + n); err != nil {
		return nil, err
	}

	// With no context, the cache can be left out.
	var c *kvCache
	if m.pos > 0 {
		c = m.cache
	}
	g, in := m.steps[m.cache.size], m.in
	if n > 1 || c == nil {
		g, in = m.build(n, c), autograd.NewInferrer(m.acc)
		defer autograd.Release(g.owned()...)
		defer in.Close()
	} else if g == nil {
		g = m.build(1, c)
		m.steps[c.size] = g
	}
	if err := m.set(g, tokens, m.pos); err != nil {
		return nil, err
	}
	roots := slices.Concat(g.k, g.v, []*autograd.Value{g.logits})
	// Even if it fails, the graph may write to the cache.
	m.written = m.pos + n
	if err := in.Infer(roots); err != nil {
		return nil, err
	}
	if err := m.write(g); err != nil {
		return nil, err
	}
	m.pos += n
	m.ran += n
	m.tokens = append(m.tokens, tokens...)
	logits := array.MakeAF32(g.logits.Shape...)
	if err := g.logits.Get(logits); err != nil {
		return nil, err
	}
	return logits.V, nil
}

// write copies the keys and values of a graph's tokens into the cache, at
// m.pos, unless the graph did so itself.
//
// Graphs for one token do, with AddRows, which adds them into their cache rows,
// which are zero.  That takes the rows as data: the position changes at every
// step, and wgpuops sets up a SliceInto for each start it's given, which would
// take longer than the step.
func (m *Model) write(g *graph) error {
	if g.inPlace {
		return nil
	}
	c := m.cache
	for i, l := range m.layers {
		at := m.pos - m.base
		if l.global {
			at = m.pos
		}
		if err := m.acc.SliceInto(g.k[i].Y, c.k[i].Y, 2, at, false); err != nil {
			return err
		}
		if err := m.acc.SliceInto(g.v[i].Y, c.v[i].Y, 2, at, false); err != nil {
			return err
		}
	}
	return nil
}

// shift drops the oldest positions from the sliding caches, keeping the
// window before m.pos, which leaves room for span tokens.
func (m *Model) shift() error {
	c, cfg := m.cache, m.Config
	drop := m.pos - m.base - cfg.Window
	if drop <= 0 {
		return nil
	}
	keep := c.slidingSize - drop
	tmp, err := m.acc.Alloc(1, cfg.Sliding.KVHeads, keep, cfg.Sliding.HeadDim)
	if err != nil {
		return err
	}
	defer m.acc.Free(tmp)
	for i, l := range m.layers {
		if l.global {
			continue
		}
		for _, t := range []*autograd.Value{c.k[i], c.v[i]} {
			if err := m.acc.Slice(t.Y, tmp, 2, drop, false); err != nil {
				return err
			}
			if err := m.acc.Zero(t.Y); err != nil {
				return err
			}
			if err := m.acc.SliceInto(tmp, t.Y, 2, 0, false); err != nil {
				return err
			}
		}
	}
	m.base += drop
	return nil
}

// clearAfter zeroes the caches' positions from pos to m.written.
func (m *Model) clearAfter(pos int) error {
	if m.written <= pos {
		return nil
	}
	cfg, c := m.Config, m.cache
	for i, l := range m.layers {
		a, from, to := cfg.Sliding, pos-m.base, min(m.written-m.base, c.slidingSize)
		if l.global {
			a, from, to = cfg.Full, pos, m.written
		}
		if from >= to {
			continue
		}
		zeros, err := m.acc.Alloc(1, a.KVHeads, to-from, a.HeadDim)
		if err != nil {
			return err
		}
		for _, t := range []*autograd.Value{c.k[i], c.v[i]} {
			if err := m.acc.SliceInto(zeros, t.Y, 2, from, false); err != nil {
				m.acc.Free(zeros)
				return err
			}
		}
		m.acc.Free(zeros)
	}
	m.written = pos
	return nil
}

// cacheSize is the size of global caches for n tokens.  They grow to twice the
// size at a time.
func (m *Model) cacheSize(n int) int {
	size := 256
	for size < n {
		size *= 2
	}
	return min(size, m.opts.MaxContext)
}

// reserve makes the global caches hold at least n tokens, and the sliding
// caches too, up to slidingSize, keeping their contents.
func (m *Model) reserve(n int) error {
	if m.cache != nil && m.cache.size >= n {
		return nil
	}
	size := m.cacheSize(n)
	cfg := m.Config
	c := &kvCache{size: size, slidingSize: min(size, m.slidingSize())}
	var fresh []*autograd.Value
	for i, l := range m.layers {
		if !l.global && m.cache != nil && m.cache.slidingSize == c.slidingSize {
			c.k, c.v = append(c.k, m.cache.k[i]), append(c.v, m.cache.v[i])
			continue
		}
		a, s := cfg.Sliding, c.slidingSize
		if l.global {
			a, s = cfg.Full, size
		}
		k, v := autograd.Zeros(1, a.KVHeads, s, a.HeadDim), autograd.Zeros(1, a.KVHeads, s, a.HeadDim)
		c.k, c.v = append(c.k, k), append(c.v, v)
		fresh = append(fresh, k, v)
	}
	if err := autograd.AllocateValues(m.acc, fresh); err != nil {
		autograd.Release(fresh...)
		return fmt.Errorf("while allocating the key/value cache for %d tokens: %w", size, err)
	}
	if old := m.cache; old != nil {
		for i := range m.layers {
			if c.k[i] == old.k[i] {
				continue
			}
			if m.pos > 0 {
				for _, kv := range [][2]*autograd.Value{{old.k[i], c.k[i]}, {old.v[i], c.v[i]}} {
					if err := m.acc.SliceInto(kv[0].Y, kv[1].Y, 2, 0, false); err != nil {
						autograd.Release(fresh...)
						return err
					}
				}
			}
			autograd.Release(old.k[i], old.v[i])
		}
		for size, g := range m.steps {
			autograd.Release(g.owned()...)
			delete(m.steps, size)
		}
	}
	m.cache = c
	return nil
}

// Len returns the number of tokens in the context.
func (m *Model) Len() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.pos
}

// Truncate drops the context after its first n tokens, so that the next
// Append continues from there.  Truncate(0) starts a new context.
//
// The sliding layers keep only the keys and values of the last Window plus
// up to 256 positions.  If they've dropped some of the last Window of the n
// tokens, the next Append runs the whole context again.
func (m *Model) Truncate(n int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if n < 0 || n > m.pos {
		panic(fmt.Sprintf("gemma4: can't truncate a context of %d tokens to %d", m.pos, n))
	}
	m.pos = n
	m.tokens = m.tokens[:n]
	// The images' tokens after n are gone.
	for i := 0; i < len(m.images); i++ {
		img := &m.images[i]
		switch {
		case img.pos >= n:
			m.images = m.images[:i]
		case img.pos+img.n > n:
			img.n = n - img.pos
			img.emb = img.emb[:img.n*m.Config.Width]
		}
	}
}

// embed looks up the embeddings of tokens at positions from pos, (1,
// len(tokens), Width): the tokens', scaled by √Width, or for images' tokens,
// theirs.
func (m *Model) embed(tokens []int, pos int) (*array.AF32, error) {
	w := m.Config.Width
	scale := float32(math.Sqrt(float64(w)))
	x := array.MakeAF32(1, len(tokens), w)
	for i, id := range tokens {
		row := x.V[i*w : (i+1)*w]
		if k := m.imageAt(pos + i); k >= 0 {
			img := m.images[k]
			copy(row, img.emb[(pos+i-img.pos)*w:])
			continue
		}
		if err := m.w.row(embedding, id, row); err != nil {
			return nil, err
		}
		for j := range row {
			row[j] *= scale
		}
	}
	return x, nil
}

// Close releases everything the model holds on the accelerator, and unmaps
// the checkpoint.
func (m *Model) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.w == nil {
		return
	}
	for _, g := range m.steps {
		autograd.Release(g.owned()...)
	}
	if m.cache != nil {
		autograd.Release(m.cache.values()...)
	}
	if m.slotsSliding != nil {
		autograd.Release(m.slotsSliding, m.slotsGlobal)
	}
	if !m.isContext {
		m.in.Close()
		autograd.Release(m.parameters()...)
		m.w.close()
	}
	m.steps, m.cache, m.tokens, m.images, m.pos, m.written, m.base = nil, nil, nil, nil, 0, 0, 0
	m.vision = nil
	m.slotsSliding, m.slotsGlobal = nil, nil
	m.layers, m.norm, m.out, m.zeros = nil, nil, matrix{}, nil
	m.w = nil
}
