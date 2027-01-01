// Package qwen3 runs the Qwen3 language model (such as Qwen/Qwen3-4B): as a
// text encoder, as Z-Image uses it, which returns a layer's hidden states, or
// to predict the next token, keeping the keys and values of the tokens before
// it in a cache.
package qwen3

import (
	"fmt"
	"github.com/ahmedtd/ml/models/llm"
	"math"
	"slices"
	"sync"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Config is the shape of a Qwen3 model.
type Config struct {
	VocabSize int
	Width     int
	FF        int // hidden size of the gated feed-forward layers
	Heads     int // query heads
	KVHeads   int // key and value heads, each shared by Heads/KVHeads query heads
	HeadDim   int
	Layers    int     // layers to load and run; fewer than the checkpoint has is fine
	Theta     float64 // RoPE base
	Eps       float32 // RMSNorm epsilon

	// Head adds the final norm and the output layer, whose weights are the
	// token embeddings, to predict the next token: see Model.Append.
	Head bool
	// MaxContext is the most tokens that Append can hold, 8192 if 0. Their
	// keys and values take Layers*KVHeads*HeadDim*8 bytes each on the
	// accelerator: 288 KiB for Qwen3-4B.
	MaxContext int
	// FP32 runs prompts in float32 even on an accelerator with fast bf16
	// matrix hardware, where Append otherwise rounds their products'
	// operands to bf16 (see llm.PromptBF16).
	FP32 bool
}

func (c Config) maxContext() int {
	if c.MaxContext == 0 {
		return 8192
	}
	return c.MaxContext
}

// ZImage is the part of Qwen3-4B that Z-Image uses: all but the last of its 36
// layers, and no final norm.
var ZImage = Config{
	VocabSize: 151936,
	Width:     2560,
	FF:        9728,
	Heads:     32,
	KVHeads:   8,
	HeadDim:   128,
	Layers:    35,
	Theta:     1e6,
	Eps:       1e-6,
}

// Qwen3_4B is the whole of Qwen3-4B, to predict the next token.
var Qwen3_4B = func() Config {
	c := ZImage
	c.Layers, c.Head = 36, true
	return c
}()

// layer is one layer's weights. The linear weights are in PyTorch's (out, in)
// layout, and have no biases.
type layer struct {
	attnNorm, ffNorm *autograd.Value // (Width)
	q, k, v, o       *autograd.Value
	qNorm, kNorm     *autograd.Value // (HeadDim)
	gate, up, down   *autograd.Value
}

func (l *layer) values() []*autograd.Value {
	return []*autograd.Value{l.attnNorm, l.ffNorm, l.q, l.k, l.v, l.o, l.qNorm, l.kNorm, l.gate, l.up, l.down}
}

// Model runs a Qwen3 model on an accelerator, which holds its layers'
// weights. The token embeddings are looked up in the memory-mapped
// checkpoint, since each step uses few of them; with Config.Head, they're also
// on the accelerator, as the output layer.
//
// A model holds one context, the tokens given to Append so far. It's safe for
// concurrent use; calls are serialized.
type Model struct {
	Config Config

	// isContext is whether NewContext made it, so that it only owns its
	// context. It shares the fields up to in with the model it's of.
	isContext bool

	mu     *sync.Mutex
	acc    toolbox.Accelerator
	file   *array.MappedCheckpoint // nil once closed
	layers []layer
	norm   *autograd.Value // (Width), with Head
	out    *autograd.Value // (VocabSize, Width), with Head
	// zeros are the linear layers' biases, by size, shared by the graphs:
	// autograd.Linear would make new ones for each graph, which would stay
	// on the accelerator.
	zeros map[int]*autograd.Value

	// in runs the graphs for one token, keeping their tensors between
	// tokens.
	in *autograd.Inferrer
	// steps are the graphs for one token after others, by cache size.
	steps map[int]*graph
	cache *kvCache // nil until the first Append
	pos   int      // tokens in the context
	// written is how many positions of the cache may hold keys and
	// values: at least pos, and more after Truncate. Those after it are
	// zero.
	written int
	// slots are the cache rows of a token's keys and values, (1, KVHeads,
	// 1), for writing them; see write.
	slots *autograd.Value
}

const embedding = "model.embed_tokens.weight"

// Load reads a checkpoint with HF's tensor names
// (model.layers.0.self_attn.q_proj.weight, ...) and uploads its first
// cfg.Layers layers to acc. path is a safetensors file, or a model's
// directory as Hugging Face has it (see array.MapCheckpoint), whose
// config.json LoadConfig reads. Its weights must be BF16 or F16. Matrices are
// stored that way on acc too; the computation is in float32.
func Load(acc toolbox.Accelerator, path string, cfg Config) (*Model, error) {
	if cfg.Heads%cfg.KVHeads != 0 {
		return nil, fmt.Errorf("qwen3: %d query heads don't share %d key heads evenly", cfg.Heads, cfg.KVHeads)
	}
	file, err := array.MapCheckpoint(path)
	if err != nil {
		return nil, err
	}
	e := &Model{Config: cfg, mu: &sync.Mutex{}, acc: acc, file: file, in: autograd.NewInferrer(acc), steps: map[int]*graph{}, zeros: map[int]*autograd.Value{}}
	if err := e.load(); err != nil {
		e.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return e, nil
}

// NewContext returns a Model with the same weights, and an empty context of its
// own. It has to be closed before e is.
func (e *Model) NewContext() llm.Context {
	e.mu.Lock()
	defer e.mu.Unlock()
	return &Model{
		isContext: true,
		Config:    e.Config, mu: e.mu, acc: e.acc, file: e.file, layers: e.layers, norm: e.norm, out: e.out,
		zeros: e.zeros, in: e.in,
		steps: map[int]*graph{},
	}
}

func (e *Model) load() error {
	cfg := e.Config
	l := loader{file: e.file}
	l.check(embedding, cfg.VocabSize, cfg.Width)
	inner, kvInner := cfg.Heads*cfg.HeadDim, cfg.KVHeads*cfg.HeadDim
	for i := range cfg.Layers {
		p := fmt.Sprintf("model.layers.%d.", i)
		e.layers = append(e.layers, layer{
			attnNorm: l.vector(p+"input_layernorm.weight", cfg.Width),
			ffNorm:   l.vector(p+"post_attention_layernorm.weight", cfg.Width),
			q:        l.ropeMatrix(p+"self_attn.q_proj.weight", cfg.Heads, cfg.HeadDim, cfg.Width),
			k:        l.ropeMatrix(p+"self_attn.k_proj.weight", cfg.KVHeads, cfg.HeadDim, cfg.Width),
			v:        l.matrix(p+"self_attn.v_proj.weight", kvInner, cfg.Width),
			o:        l.matrix(p+"self_attn.o_proj.weight", cfg.Width, inner),
			qNorm:    l.ropeVector(p+"self_attn.q_norm.weight", cfg.HeadDim),
			kNorm:    l.ropeVector(p+"self_attn.k_norm.weight", cfg.HeadDim),
			gate:     l.matrix(p+"mlp.gate_proj.weight", cfg.FF, cfg.Width),
			up:       l.matrix(p+"mlp.up_proj.weight", cfg.FF, cfg.Width),
			down:     l.matrix(p+"mlp.down_proj.weight", cfg.Width, cfg.FF),
		})
	}
	if cfg.Head {
		e.norm = l.vector("model.norm.weight", cfg.Width)
		e.out = l.matrix(embedding, cfg.VocabSize, cfg.Width)
		if _, untied := e.file.Tensors["lm_head.weight"]; untied && l.err == nil {
			l.err = fmt.Errorf("the checkpoint has a separate lm_head.weight, which isn't supported")
		}
	}
	if l.err != nil {
		// Some values are nil, and none are on acc.
		e.layers, e.norm, e.out = nil, nil, nil
		return l.err
	}
	if err := autograd.AllocateValues(e.acc, e.parameters()); err != nil {
		return fmt.Errorf("while uploading weights: %w", err)
	}
	for _, v := range e.parameters() {
		if err := v.DropInit(); err != nil {
			return err
		}
	}
	return nil
}

func (e *Model) parameters() []*autograd.Value {
	var ps []*autograd.Value
	for i := range e.layers {
		ps = append(ps, e.layers[i].values()...)
	}
	if e.norm != nil {
		ps = append(ps, e.norm, e.out)
	}
	for _, z := range e.zeros {
		ps = append(ps, z)
	}
	return ps
}

// loader reads tensors, remembering the first error.
type loader struct {
	file *array.MappedCheckpoint
	err  error
}

func (l *loader) check(name string, shape ...int) bool {
	if l.err != nil {
		return false
	}
	info, ok := l.file.Tensors[name]
	switch {
	case !ok:
		l.err = fmt.Errorf("no tensor named %q", name)
	case !slices.Equal(info.Shape, shape):
		l.err = fmt.Errorf("tensor %q has shape %v, want %v", name, info.Shape, shape)
	case info.DType != "BF16" && info.DType != "F16":
		l.err = fmt.Errorf("tensor %q is %s; only BF16 and F16 are supported", name, info.DType)
	}
	return l.err == nil
}

func (l *loader) vector(name string, n int) *autograd.Value {
	if !l.check(name, n) {
		return nil
	}
	a, err := l.file.ReadAF32(name)
	if err != nil {
		l.err = err
		return nil
	}
	return autograd.Concrete(a)
}

func (l *loader) matrix(name string, out, in int) *autograd.Value {
	if !l.check(name, out, in) {
		return nil
	}
	bits, dtype, err := l.file.View16(name)
	if err != nil {
		l.err = err
		return nil
	}
	if dtype == "BF16" {
		return autograd.Concrete16(tensor.BF16, bits, out, in)
	}
	return autograd.Concrete16(tensor.F16, bits, out, in)
}

// kvCache holds the keys and values of the tokens in the context, for each
// layer: (1, KVHeads, size, HeadDim), with the keys after RoPE.
type kvCache struct {
	size int
	k, v []*autograd.Value
}

func (c *kvCache) values() []*autograd.Value { return append(slices.Clone(c.k), c.v...) }

// Qwen's RoPE rotates features j and j + HeadDim/2 of each head together,
// and Rope adjacent ones. So the rows of the query and key weights, and their
// norms' weights, are reordered as they're loaded, putting feature j +
// HeadDim/2 after feature j: queries and keys come out ready for Rope.
// Attention only uses dot products of queries with keys, which the order
// doesn't change.

// ropeOrder returns the old index of each feature of a head, in the new
// order: 0, HeadDim/2, 1, HeadDim/2+1, ...
func ropeOrder(headDim int) []int {
	order := make([]int, headDim)
	for j := range headDim / 2 {
		order[2*j], order[2*j+1] = j, j+headDim/2
	}
	return order
}

// ropeMatrix is matrix for a query or key weight, (heads*headDim, in), with
// each head's rows in RoPE order.
func (l *loader) ropeMatrix(name string, heads, headDim, in int) *autograd.Value {
	if !l.check(name, heads*headDim, in) {
		return nil
	}
	bits, dtype, err := l.file.View16(name)
	if err != nil {
		l.err = err
		return nil
	}
	out := make([]uint16, len(bits))
	order := ropeOrder(headDim)
	for h := range heads {
		for j, old := range order {
			copy(out[(h*headDim+j)*in:(h*headDim+j+1)*in], bits[(h*headDim+old)*in:])
		}
	}
	if dtype == "BF16" {
		return autograd.Concrete16(tensor.BF16, out, heads*headDim, in)
	}
	return autograd.Concrete16(tensor.F16, out, heads*headDim, in)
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

// graph is the model applied to n tokens that follow cache tokens of the
// context, whose keys and values are in a kvCache of that size: those at
// positions from pos up, which is set at each run, are ignored.
type graph struct {
	n, cache int

	// hidden[i] is the input to layer i, (1, n, Width). hidden[0] is the
	// tokens' embeddings, and hidden[Layers] is the last layer's output.
	hidden []*autograd.Value
	// The rotations of the tokens' positions, (n, HeadDim/2).
	cos, sin *autograd.Value
	// mask hides keys from queries, (G*n, cache+n) with G =
	// Heads/KVHeads: see build.
	mask *autograd.Value
	// k[i] and v[i] are layer i's keys and values of the tokens, (1,
	// KVHeads, n, HeadDim), to add to the cache, unless inPlace.
	k, v []*autograd.Value
	// inPlace is whether the graph adds its token's keys and values to the
	// cache itself, and attends to them there, rather than to a copy of the
	// cache with them at the end. Graphs for one token do.
	inPlace bool
	// logits are the scores of the token after the last one, (1, 1,
	// VocabSize), with Head.
	logits *autograd.Value
}

// owned are the graph's values that aren't shared with other graphs.
func (g *graph) owned() []*autograd.Value {
	vs := slices.Concat(g.hidden, []*autograd.Value{g.cos, g.sin, g.mask}, g.k, g.v)
	if g.logits != nil {
		vs = append(vs, g.logits)
	}
	return vs
}

// build makes the graph for n tokens after a cache of the given size, which
// is c's (unused if 0).
//
// Grouped-query attention: each key head serves G = Heads/KVHeads query
// heads, query head h using key head h/G. Rather than repeating the keys and
// values for each query head, the queries that share a key head are stacked:
// attention runs over KVHeads heads, with G*n queries each, query t*G+j
// being token t's query head (key head)*G+j.
//
// The keys and values are kept by head, (1, KVHeads, tokens, HeadDim), as
// attention uses them, so that the cache needn't be rearranged at each step.
func (e *Model) build(n int, c *kvCache) *graph {
	cfg := e.Config
	cache := 0
	if c != nil {
		cache = c.size
	}
	G, dh := cfg.Heads/cfg.KVHeads, cfg.HeadDim
	inPlace := n == 1 && c != nil
	keys := cache + n
	if inPlace {
		keys = cache
		if e.slots == nil {
			e.slots = autograd.Zeros(1, cfg.KVHeads, 1)
		}
	}
	g := &graph{
		inPlace: inPlace,
		n:       n,
		cache:   cache,
		hidden:  []*autograd.Value{autograd.Zeros(1, n, cfg.Width)},
		cos:     autograd.Zeros(n, dh/2),
		sin:     autograd.Zeros(n, dh/2),
		mask:    autograd.Zeros(G*n, keys),
	}
	scale := float32(1 / math.Sqrt(float64(dh)))

	linear := func(x, w *autograd.Value) *autograd.Value {
		b, ok := e.zeros[w.Shape[0]]
		if !ok {
			b = autograd.Concrete(array.MakeAF32(w.Shape[0]))
			e.zeros[w.Shape[0]] = b
		}
		return autograd.Linear(x, w, b)
	}
	// heads splits (1, n, heads*HeadDim) into heads, normalizes them, and
	// rotates them: (1, n, heads, HeadDim).
	heads := func(x, norm *autograd.Value, heads int) *autograd.Value {
		x = autograd.RMSNorm(autograd.Reshape(x, 1, n, heads, dh), norm, cfg.Eps)
		return autograd.Rope(x, g.cos, g.sin)
	}
	// With one token, these permutes are reshapes.
	byHead := func(x *autograd.Value) *autograd.Value { // (1, n, KVHeads, HeadDim) to (1, KVHeads, n, HeadDim)
		return autograd.Permute(x, 0, 2, 1, 3)
	}
	x := g.hidden[0]
	for i, l := range e.layers {
		h := autograd.RMSNorm(x, l.attnNorm, cfg.Eps)
		// The queries, stacked: (1, KVHeads, n*G, HeadDim).
		q := autograd.Reshape(heads(linear(h, l.q), l.qNorm, cfg.Heads), 1, n, cfg.KVHeads, G, dh)
		q = autograd.Reshape(autograd.Permute(q, 0, 2, 1, 3, 4), 1, cfg.KVHeads, n*G, dh)
		k := byHead(heads(linear(h, l.k), l.kNorm, cfg.KVHeads))
		v := byHead(autograd.Reshape(linear(h, l.v), 1, n, cfg.KVHeads, dh))
		if inPlace {
			k, v = autograd.AddRows(c.k[i], e.slots, k), autograd.AddRows(c.v[i], e.slots, v)
		} else {
			g.k, g.v = append(g.k, k), append(g.v, v)
		}
		if c != nil && !inPlace {
			k, v = autograd.Concat(2, c.k[i], k), autograd.Concat(2, c.v[i], v)
		}
		scores := autograd.MatMul(q, k, matmul.Params{TransB: true, Scale: scale})
		a := autograd.MatMul(autograd.Softmax(autograd.Add(scores, g.mask)), v, matmul.Params{})
		// (1, KVHeads, n, G, HeadDim) to (1, n, Heads*HeadDim).
		a = autograd.Permute(autograd.Reshape(a, 1, cfg.KVHeads, n, G, dh), 0, 2, 1, 3, 4)
		x = autograd.Add(x, linear(autograd.Reshape(a, 1, n, cfg.Heads*dh), l.o))

		h = autograd.RMSNorm(x, l.ffNorm, cfg.Eps)
		gated := autograd.Mul(autograd.Activate(act.SiLU, linear(h, l.gate)), linear(h, l.up))
		x = autograd.Add(x, linear(gated, l.down))
		g.hidden = append(g.hidden, x)
	}
	if cfg.Head {
		if n > 1 {
			x = autograd.Slice(x, 1, n-1, 1)
		}
		g.logits = linear(autograd.RMSNorm(x, e.norm, cfg.Eps), e.out)
	}
	return g
}

// set uploads the graph's inputs for tokens at positions from pos up.
func (e *Model) set(g *graph, tokens []int, pos int) error {
	if len(tokens) != g.n {
		panic(fmt.Sprintf("qwen3: %d tokens for a graph of %d", len(tokens), g.n))
	}
	x, err := e.embed(tokens)
	if err != nil {
		return err
	}
	cos, sin := ropeTables(e.Config, pos, g.n)
	G := e.Config.Heads / e.Config.KVHeads
	for _, in := range []struct {
		v *autograd.Value
		a *array.AF32
	}{{g.hidden[0], x}, {g.cos, cos}, {g.sin, sin}, {g.mask, mask(G, g.n, g.cache, pos, g.inPlace)}} {
		if err := in.v.Set(e.acc, in.a); err != nil {
			return err
		}
	}
	if !g.inPlace {
		return nil
	}
	// The rows of the caches, seen as (KVHeads*size, HeadDim).
	slots := array.MakeAF32(e.slots.Shape...)
	for h := range slots.V {
		slots.V[h] = float32(h*g.cache + pos)
	}
	return e.slots.Set(e.acc, slots)
}

// mask returns the attention mask of a graph: query t*G+j, of the token at
// position pos+t, sees the cached keys before pos, and the graph's tokens up
// to itself. Those follow the cached keys, or, if inPlace, are among them.
func mask(G, n, cache, pos int, inPlace bool) *array.AF32 {
	keys, end := cache+n, pos // end is the end of the cached keys
	if inPlace {
		keys, end = cache, pos+n
	}
	m := array.MakeAF32(G*n, keys)
	for t := range n {
		row := make([]float32, keys)
		for j := range row {
			if j < cache && (j >= end || j > pos+t) || j >= cache && j-cache > t {
				row[j] = autograd.MaskedScore
			}
		}
		for i := range G {
			copy(m.V[(t*G+i)*keys:], row)
		}
	}
	return m
}

// ropeTables returns the cosines and sines of the rotation angles of
// positions pos to pos+n-1, (n, HeadDim/2): p * theta^(-2j/HeadDim), rounded
// to float32 at each step as PyTorch does.
func ropeTables(cfg Config, pos, n int) (cos, sin *array.AF32) {
	half := cfg.HeadDim / 2
	cos, sin = array.MakeAF32(n, half), array.MakeAF32(n, half)
	for j := range half {
		freq := 1 / float32(math.Pow(cfg.Theta, float64(float32(2*j)/float32(cfg.HeadDim))))
		for t := range n {
			a := float64(freq * float32(pos+t))
			cos.V[t*half+j], sin.V[t*half+j] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	return cos, sin
}

// Encode returns the output of the last loaded layer, (len(tokens), Width).
// Each token attends only to itself and those before it. It doesn't use or
// change the context of Append.
func (e *Model) Encode(tokens []int) (*array.AF32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	g, err := e.encode(tokens, e.Config.Layers)
	if err != nil {
		return nil, err
	}
	defer autograd.Release(g.owned()...)
	last := g.hidden[e.Config.Layers]
	out := array.MakeAF32(last.Shape...)
	if err := last.Get(out); err != nil {
		return nil, err
	}
	out.Shape = out.Shape[1:]
	return out, nil
}

// encode evaluates the hidden states with the given indices, in a graph that
// the caller must release.
func (e *Model) encode(tokens []int, hidden ...int) (*graph, error) {
	if err := e.check(tokens); err != nil {
		return nil, err
	}
	g := e.build(len(tokens), nil)
	if err := e.set(g, tokens, 0); err != nil {
		autograd.Release(g.owned()...)
		return nil, err
	}
	var roots []*autograd.Value
	for _, i := range hidden {
		roots = append(roots, g.hidden[i])
	}
	if err := autograd.Infer(e.acc, roots); err != nil {
		autograd.Release(g.owned()...)
		return nil, err
	}
	return g, nil
}

func (e *Model) check(tokens []int) error {
	if e.file == nil {
		return fmt.Errorf("qwen3: the model is closed")
	}
	if len(tokens) == 0 {
		return fmt.Errorf("qwen3: no tokens")
	}
	return nil
}

// Append adds tokens to the context, and returns the scores (logits) of the
// token that follows them, (VocabSize). The model must have Config.Head.
//
// The keys and values of the tokens are cached, so each token is only run
// through the model once. The cache grows in steps, each twice the size of
// the last, to Config.MaxContext tokens. Many tokens are run in chunks of at
// most appendChunk, so that their attention scores fit in memory: see
// llm.PromptChunk.
func (e *Model) Append(tokens []int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.pos+len(tokens) > e.Config.maxContext() {
		return nil, fmt.Errorf("qwen3: %d more tokens would exceed the context of %d (with %d already)", len(tokens), e.Config.maxContext(), e.pos)
	}
	defer llm.PromptBF16(e.acc, len(tokens), e.Config.FP32)()
	for {
		n := llm.PromptChunk(appendChunk, e.Config.Heads, e.cacheSize(min(e.pos+len(tokens), e.pos+appendChunk)))
		if len(tokens) <= n {
			return e.append(tokens)
		}
		if _, err := e.append(tokens[:n]); err != nil {
			return nil, err
		}
		tokens = tokens[n:]
	}
}

// appendChunk is the most tokens that run through the model at once. For
// Qwen3-4B with 8192 tokens of context, their attention scores take 285 MB.
const appendChunk = 256

func (e *Model) append(tokens []int) ([]float32, error) {
	cfg := e.Config
	if !cfg.Head {
		return nil, fmt.Errorf("qwen3: the model has no output layer (Config.Head)")
	}
	if err := e.check(tokens); err != nil {
		return nil, err
	}
	n := len(tokens)
	if err := e.clearAfter(e.pos); err != nil {
		return nil, err
	}
	if err := e.reserve(e.pos + n); err != nil {
		return nil, err
	}

	// With no context, the cache can be left out.
	var c *kvCache
	if e.pos > 0 {
		c = e.cache
	}
	g, in := e.steps[e.cache.size], e.in
	if n > 1 || c == nil {
		g, in = e.build(n, c), autograd.NewInferrer(e.acc)
		defer autograd.Release(g.owned()...)
		defer in.Close()
	} else if g == nil {
		g = e.build(1, c)
		e.steps[c.size] = g
	}
	if err := e.set(g, tokens, e.pos); err != nil {
		return nil, err
	}
	roots := slices.Concat(g.k, g.v, []*autograd.Value{g.logits})
	// Even if it fails, the graph may write to the cache.
	e.written = e.pos + n
	if err := in.Infer(roots); err != nil {
		return nil, err
	}
	if err := e.write(g); err != nil {
		return nil, err
	}
	e.pos += n
	logits := array.MakeAF32(g.logits.Shape...)
	if err := g.logits.Get(logits); err != nil {
		return nil, err
	}
	return logits.V, nil
}

// write copies the keys and values of a graph's tokens into the cache, at
// e.pos, unless the graph did so itself.
//
// Graphs for one token do, with AddRows, which adds them into their cache
// rows, which are zero. That takes the rows as data: the position changes at
// every step, and wgpuops sets up a SliceInto for each start it's given, which
// would take longer than the step.
func (e *Model) write(g *graph) error {
	if g.inPlace {
		return nil
	}
	for i := range e.layers {
		if err := e.acc.SliceInto(g.k[i].Y, e.cache.k[i].Y, 2, e.pos, false); err != nil {
			return err
		}
		if err := e.acc.SliceInto(g.v[i].Y, e.cache.v[i].Y, 2, e.pos, false); err != nil {
			return err
		}
	}
	return nil
}

// clearAfter zeroes the cache's positions from pos to e.written.
func (e *Model) clearAfter(pos int) error {
	if e.written <= pos {
		return nil
	}
	cfg := e.Config
	zeros, err := e.acc.Alloc(1, cfg.KVHeads, e.written-pos, cfg.HeadDim)
	if err != nil {
		return err
	}
	defer e.acc.Free(zeros)
	for _, t := range e.cache.values() {
		if err := e.acc.SliceInto(zeros, t.Y, 2, pos, false); err != nil {
			return err
		}
	}
	e.written = pos
	return nil
}

// cacheSize is the size of a cache for n tokens. It grows to twice the size at
// a time.
func (e *Model) cacheSize(n int) int {
	size := 256
	for size < n {
		size *= 2
	}
	return min(size, e.Config.maxContext())
}

// reserve makes the cache hold at least n tokens, keeping its contents.
func (e *Model) reserve(n int) error {
	if e.cache != nil && e.cache.size >= n {
		return nil
	}
	size := e.cacheSize(n)
	c := &kvCache{size: size}
	cfg := e.Config
	for range e.layers {
		c.k = append(c.k, autograd.Zeros(1, cfg.KVHeads, size, cfg.HeadDim))
		c.v = append(c.v, autograd.Zeros(1, cfg.KVHeads, size, cfg.HeadDim))
	}
	if err := autograd.AllocateValues(e.acc, c.values()); err != nil {
		autograd.Release(c.values()...)
		return fmt.Errorf("while allocating the key/value cache for %d tokens: %w", size, err)
	}
	if old := e.cache; old != nil {
		if e.pos > 0 {
			for i := range e.layers {
				for _, kv := range [][2]*autograd.Value{{old.k[i], c.k[i]}, {old.v[i], c.v[i]}} {
					if err := e.acc.SliceInto(kv[0].Y, kv[1].Y, 2, 0, false); err != nil {
						autograd.Release(c.values()...)
						return err
					}
				}
			}
		}
		autograd.Release(old.values()...)
		for size, g := range e.steps {
			autograd.Release(g.owned()...)
			delete(e.steps, size)
		}
	}
	e.cache = c
	return nil
}

// Len returns the number of tokens in the context.
func (e *Model) Len() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.pos
}

// Truncate drops the context after its first n tokens, so that the next
// Append continues from there. Truncate(0) starts a new context.
func (e *Model) Truncate(n int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if n < 0 || n > e.pos {
		panic(fmt.Sprintf("qwen3: can't truncate a context of %d tokens to %d", e.pos, n))
	}
	e.pos = n
}

// embed looks up the tokens' embeddings, (1, len(tokens), Width).
func (e *Model) embed(tokens []int) (*array.AF32, error) {
	bits, dtype, err := e.file.View16(embedding)
	if err != nil {
		return nil, err
	}
	convert := array.F16ToF32
	if dtype == "BF16" {
		convert = array.BF16ToF32
	}
	w := e.Config.Width
	x := array.MakeAF32(1, len(tokens), w)
	for i, id := range tokens {
		if id < 0 || id >= e.Config.VocabSize {
			return nil, fmt.Errorf("qwen3: token %d is not in the vocabulary", id)
		}
		convert(x.V[i*w:(i+1)*w], bits[id*w:(id+1)*w])
	}
	return x, nil
}

// Close releases everything the model holds on the accelerator, and unmaps
// the checkpoint.
func (e *Model) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.file == nil {
		return
	}
	for _, g := range e.steps {
		autograd.Release(g.owned()...)
	}
	if e.cache != nil {
		autograd.Release(e.cache.values()...)
	}
	if e.slots != nil {
		autograd.Release(e.slots)
	}
	if !e.isContext {
		e.in.Close()
		autograd.Release(e.parameters()...)
		e.file.Close()
	}
	e.steps, e.cache, e.pos, e.written, e.slots = nil, nil, 0, 0, nil
	e.layers, e.norm, e.out, e.zeros = nil, nil, nil, nil
	e.file = nil
}
