// Package qwen3 runs the Qwen3 language model as a text encoder, as Z-Image
// uses it (Qwen3-4B, qwen_3_4b.safetensors): it returns a layer's hidden
// states, not predictions of the next token.
package qwen3

import (
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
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

// Encoder runs a Qwen3 model on an accelerator, which holds its layers'
// weights. The token embeddings stay in the memory-mapped checkpoint, since
// each prompt uses few of them. It's safe for concurrent use; calls are
// serialized.
type Encoder struct {
	Config Config

	mu     sync.Mutex
	acc    toolbox.Accelerator
	file   *array.MappedSafeTensors // nil once closed
	layers []layer
	graphs map[int]*graph // by number of tokens
}

const embedding = "model.embed_tokens.weight"

// Load reads a checkpoint with HF's tensor names
// (model.layers.0.self_attn.q_proj.weight, ...) and uploads its first
// cfg.Layers layers to acc. Its weights must be BF16 or F16. Matrices are
// stored that way on acc too; the computation is in float32.
func Load(acc toolbox.Accelerator, path string, cfg Config) (*Encoder, error) {
	file, err := array.MapSafeTensors(path)
	if err != nil {
		return nil, err
	}
	e := &Encoder{Config: cfg, acc: acc, file: file, graphs: map[int]*graph{}}
	if err := e.load(); err != nil {
		e.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return e, nil
}

func (e *Encoder) load() error {
	cfg := e.Config
	l := loader{file: e.file}
	l.check(embedding, cfg.VocabSize, cfg.Width)
	inner, kvInner := cfg.Heads*cfg.HeadDim, cfg.KVHeads*cfg.HeadDim
	for i := range cfg.Layers {
		p := fmt.Sprintf("model.layers.%d.", i)
		e.layers = append(e.layers, layer{
			attnNorm: l.vector(p+"input_layernorm.weight", cfg.Width),
			ffNorm:   l.vector(p+"post_attention_layernorm.weight", cfg.Width),
			q:        l.matrix(p+"self_attn.q_proj.weight", inner, cfg.Width),
			k:        l.matrix(p+"self_attn.k_proj.weight", kvInner, cfg.Width),
			v:        l.matrix(p+"self_attn.v_proj.weight", kvInner, cfg.Width),
			o:        l.matrix(p+"self_attn.o_proj.weight", cfg.Width, inner),
			qNorm:    l.vector(p+"self_attn.q_norm.weight", cfg.HeadDim),
			kNorm:    l.vector(p+"self_attn.k_norm.weight", cfg.HeadDim),
			gate:     l.matrix(p+"mlp.gate_proj.weight", cfg.FF, cfg.Width),
			up:       l.matrix(p+"mlp.up_proj.weight", cfg.FF, cfg.Width),
			down:     l.matrix(p+"mlp.down_proj.weight", cfg.Width, cfg.FF),
		})
	}
	if l.err != nil {
		// Some values are nil, and none are on acc.
		e.layers = nil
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

func (e *Encoder) parameters() []*autograd.Value {
	var ps []*autograd.Value
	for i := range e.layers {
		ps = append(ps, e.layers[i].values()...)
	}
	return ps
}

// loader reads tensors, remembering the first error.
type loader struct {
	file *array.MappedSafeTensors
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

// graph is the model applied to one sequence of a fixed length.
type graph struct {
	// hidden[i] is the input to layer i, (1, T, Width). hidden[0] is the
	// tokens' embeddings, which are set for each sequence, and
	// hidden[Layers] is the last layer's output.
	hidden []*autograd.Value
}

func (e *Encoder) build(t int) *graph {
	cfg := e.Config
	x := autograd.Concrete(array.MakeAF32(1, t, cfg.Width))
	g := &graph{hidden: []*autograd.Value{x}}
	cos, sin := autograd.RopeAngles(ropeAngles(cfg, t), t, cfg.HeadDim/2)
	mask := autograd.CausalMask(t)
	scale := float32(1 / math.Sqrt(float64(cfg.HeadDim)))

	linear := func(x, w *autograd.Value) *autograd.Value { return autograd.Linear(x, w, nil) }
	rope := func(x *autograd.Value, heads int) *autograd.Value {
		// Qwen rotates features j and j + HeadDim/2 together, and Rope
		// adjacent ones. The features can stay in Rope's order, since
		// attention only uses dot products of queries and keys.
		x = autograd.Permute(autograd.Reshape(x, 1, t*heads, 2, cfg.HeadDim/2), 0, 1, 3, 2)
		return autograd.Rope(autograd.Reshape(x, 1, t, heads, cfg.HeadDim), cos, sin)
	}
	// shareHeads repeats each of the KVHeads heads for the query heads that
	// share it: (1, T, KVHeads, HeadDim) to (1, T, Heads*HeadDim).
	shareHeads := func(x *autograd.Value) *autograd.Value {
		x = autograd.Reshape(x, 1, t, cfg.KVHeads, 1, cfg.HeadDim)
		return autograd.Reshape(autograd.Concat(3, slices.Repeat([]*autograd.Value{x}, cfg.Heads/cfg.KVHeads)...), 1, t, cfg.Heads*cfg.HeadDim)
	}
	for _, l := range e.layers {
		h := autograd.RMSNorm(x, l.attnNorm, cfg.Eps)
		q := autograd.RMSNorm(autograd.Reshape(linear(h, l.q), 1, t, cfg.Heads, cfg.HeadDim), l.qNorm, cfg.Eps)
		k := autograd.RMSNorm(autograd.Reshape(linear(h, l.k), 1, t, cfg.KVHeads, cfg.HeadDim), l.kNorm, cfg.Eps)
		q = autograd.Reshape(rope(q, cfg.Heads), 1, t, cfg.Heads*cfg.HeadDim)
		k = shareHeads(rope(k, cfg.KVHeads))
		v := shareHeads(linear(h, l.v))
		x = autograd.Add(x, linear(autograd.Attention(q, k, v, cfg.Heads, scale, mask), l.o))

		h = autograd.RMSNorm(x, l.ffNorm, cfg.Eps)
		gated := autograd.Mul(autograd.Activate(act.SiLU, linear(h, l.gate)), linear(h, l.up))
		x = autograd.Add(x, linear(gated, l.down))
		g.hidden = append(g.hidden, x)
	}
	return g
}

// ropeAngles returns the rotation angles of positions 0 to t-1, (t,
// HeadDim/2): pos * theta^(-2j/HeadDim), rounded to float32 at each step as
// PyTorch does.
func ropeAngles(cfg Config, t int) []float64 {
	half := cfg.HeadDim / 2
	angles := make([]float64, t*half)
	for j := range half {
		freq := 1 / float32(math.Pow(cfg.Theta, float64(float32(2*j)/float32(cfg.HeadDim))))
		for pos := range t {
			angles[pos*half+j] = float64(freq * float32(pos))
		}
	}
	return angles
}

// Encode returns the output of the last loaded layer, (len(tokens), Width).
// Each token attends only to itself and those before it.
func (e *Encoder) Encode(tokens []int) (*array.AF32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	g, err := e.run(tokens, e.Config.Layers)
	if err != nil {
		return nil, err
	}
	last := g.hidden[e.Config.Layers]
	out := array.MakeAF32(last.Shape...)
	if err := last.Get(out); err != nil {
		return nil, err
	}
	out.Shape = out.Shape[1:]
	return out, nil
}

// run evaluates the hidden states with the given indices.
func (e *Encoder) run(tokens []int, hidden ...int) (*graph, error) {
	if e.file == nil {
		return nil, fmt.Errorf("qwen3: encoder is closed")
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("qwen3: nothing to encode")
	}
	x, err := e.embed(tokens)
	if err != nil {
		return nil, err
	}
	g, ok := e.graphs[len(tokens)]
	if !ok {
		g = e.build(len(tokens))
		e.graphs[len(tokens)] = g
	}
	if err := g.hidden[0].Set(e.acc, x); err != nil {
		return nil, err
	}
	var roots []*autograd.Value
	for _, i := range hidden {
		roots = append(roots, g.hidden[i])
	}
	return g, autograd.Infer(e.acc, roots)
}

// embed looks up the tokens' embeddings, (1, len(tokens), Width).
func (e *Encoder) embed(tokens []int) (*array.AF32, error) {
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

// Close releases everything the encoder holds on the accelerator, and unmaps
// the checkpoint.
func (e *Encoder) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.file == nil {
		return
	}
	for _, g := range e.graphs {
		autograd.Free(g.hidden)
	}
	autograd.Free(e.parameters())
	e.graphs, e.layers = nil, nil
	e.file.Close()
	e.file = nil
}
