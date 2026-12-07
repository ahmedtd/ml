// Package t5 implements the encoder of Google's T5 v1.1, as used by Flux and
// SD3 (T5-XXL, t5xxl_fp16.safetensors), on top of toolbox/autograd.
//
// Flux conditions on the encoder's full output sequence.
package t5

import (
	"fmt"
	"math"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// Config is the shape of a T5 v1.1 encoder.
type Config struct {
	VocabSize   int
	Width       int // d_model
	Heads       int
	HeadDim     int // d_kv
	Layers      int // blocks to load and run; fewer than the checkpoint has is fine
	FF          int // d_ff, the hidden size of each gated feed-forward layer
	NumBuckets  int // relative position buckets
	MaxDistance int // relative distance beyond which all positions share a bucket
	Activation  act.Activation
	Eps         float32 // RMSNorm epsilon
}

// XXL is the configuration of T5 v1.1 XXL's encoder (t5xxl_fp16.safetensors).
var XXL = Config{
	VocabSize:   32128,
	Width:       4096,
	Heads:       64,
	HeadDim:     64,
	Layers:      24,
	FF:          10240,
	NumBuckets:  32,
	MaxDistance: 128,
	Activation:  act.GELUTanh,
	Eps:         1e-6,
}

// Block is one encoder block's weights. The linear weights are in PyTorch's
// (out, in) layout, and have no biases.
type Block struct {
	AttnNorm   *autograd.Value // (Width)
	Q, K, V, O *autograd.Value
	FFNorm     *autograd.Value // (Width)
	WI0, WI1   *autograd.Value // (FF, Width): gate and value
	WO         *autograd.Value // (Width, FF)
}

// Model holds the weights of a T5 encoder. They are frozen: F16 weights in
// the checkpoint stay F16 on the accelerator (see autograd.ConcreteF16),
// which halves their memory but means they can't be trained.
type Model struct {
	Config       Config
	Embedding    *autograd.Value // (VocabSize, Width)
	RelativeBias *autograd.Value // (NumBuckets, Heads), shared by all blocks
	Blocks       []Block
	FinalNorm    *autograd.Value // (Width)
}

// Parameters returns every weight of the model.
func (m *Model) Parameters() []*autograd.Value {
	ps := []*autograd.Value{m.Embedding, m.RelativeBias, m.FinalNorm}
	for _, b := range m.Blocks {
		ps = append(ps, b.AttnNorm, b.Q, b.K, b.V, b.O, b.FFNorm, b.WI0, b.WI1, b.WO)
	}
	return ps
}

// Load reads a model from a checkpoint with HF T5EncoderModel tensor names
// (encoder.block.0.layer.0.SelfAttention.q.weight, ...), such as
// t5xxl_fp16.safetensors. Only the first cfg.Layers blocks are loaded.
//
// The large weights (embedding and linear layers) keep their F16 storage if
// the checkpoint has it; anything else is converted to float32.
func Load(f *array.SafeTensorsFile, cfg Config) (*Model, error) {
	return load(f, f.Read16, cfg)
}

// load is Load, with read16 to read F16 tensors.
func load(f *array.SafeTensorsFile, read16 func(name string) ([]uint16, string, error), cfg Config) (*Model, error) {
	l := loader{f: f, read16: read16}
	inner := cfg.Heads * cfg.HeadDim
	m := &Model{
		Config:       cfg,
		Embedding:    l.weight("encoder.embed_tokens.weight", cfg.VocabSize, cfg.Width),
		RelativeBias: l.f32("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", cfg.NumBuckets, cfg.Heads),
		FinalNorm:    l.f32("encoder.final_layer_norm.weight", cfg.Width),
	}
	for i := range cfg.Layers {
		p := fmt.Sprintf("encoder.block.%d.layer.", i)
		m.Blocks = append(m.Blocks, Block{
			AttnNorm: l.f32(p+"0.layer_norm.weight", cfg.Width),
			Q:        l.weight(p+"0.SelfAttention.q.weight", inner, cfg.Width),
			K:        l.weight(p+"0.SelfAttention.k.weight", inner, cfg.Width),
			V:        l.weight(p+"0.SelfAttention.v.weight", inner, cfg.Width),
			O:        l.weight(p+"0.SelfAttention.o.weight", cfg.Width, inner),
			FFNorm:   l.f32(p+"1.layer_norm.weight", cfg.Width),
			WI0:      l.weight(p+"1.DenseReluDense.wi_0.weight", cfg.FF, cfg.Width),
			WI1:      l.weight(p+"1.DenseReluDense.wi_1.weight", cfg.FF, cfg.Width),
			WO:       l.weight(p+"1.DenseReluDense.wo.weight", cfg.Width, cfg.FF),
		})
	}
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}

// loader reads tensors, remembering the first error.
type loader struct {
	f      *array.SafeTensorsFile
	read16 func(name string) ([]uint16, string, error)
	err    error
}

func (l *loader) check(name string, shape []int) bool {
	if l.err != nil {
		return false
	}
	info, ok := l.f.Tensors[name]
	if !ok {
		l.err = fmt.Errorf("no tensor named %q", name)
		return false
	}
	if !slices.Equal(info.Shape, shape) {
		l.err = fmt.Errorf("tensor %q has shape %v, want %v", name, info.Shape, shape)
		return false
	}
	return true
}

// f32 reads a tensor as float32.
func (l *loader) f32(name string, shape ...int) *autograd.Value {
	if !l.check(name, shape) {
		return nil
	}
	a, err := l.f.ReadAF32(name)
	if err != nil {
		l.err = err
		return nil
	}
	return autograd.Concrete(a)
}

// weight reads a large weight, keeping F16 storage.
func (l *loader) weight(name string, shape ...int) *autograd.Value {
	if !l.check(name, shape) {
		return nil
	}
	if l.f.Tensors[name].DType != "F16" {
		return l.f32(name, shape...)
	}
	bits, _, err := l.read16(name)
	if err != nil {
		l.err = err
		return nil
	}
	return autograd.ConcreteF16(bits, shape...)
}

// RelativePositionBucket is T5's bidirectional relative position bucket for
// a key at offset rel from its query (key position minus query position).
// Half the buckets are for positive offsets. Within each half, offsets below
// numBuckets/4 get their own bucket, and larger ones share logarithmically
// sized buckets up to maxDistance.
//
// It reproduces HF's float32 arithmetic, including truncation of the
// logarithm, so the buckets match exactly.
func RelativePositionBucket(rel, numBuckets, maxDistance int) int {
	n := numBuckets / 2
	bucket := 0
	if rel > 0 {
		bucket = n
	}
	if rel < 0 {
		rel = -rel
	}
	maxExact := n / 2
	if rel < maxExact {
		return bucket + rel
	}
	logRatio := float32(math.Log(float64(float32(rel) / float32(maxExact))))
	scale := float32(math.Log(float64(maxDistance) / float64(maxExact)))
	large := maxExact + int(logRatio/scale*float32(n-maxExact))
	return bucket + min(large, n-1)
}

// Graph is the computation graph of a model applied to a fixed-size batch of
// token sequences. Feed it with SetTokens, then evaluate the outputs you need
// with autograd.Infer (or autograd.ForwardEvaluate).
type Graph struct {
	Batch, SeqLen int

	// Tokens (Batch, SeqLen) holds the token ids.
	Tokens *autograd.Value

	// Hidden[i] is the input to block i, (Batch, SeqLen, Width): Hidden[0] is
	// the embedding output, and Hidden[Layers] the last block's output.
	Hidden []*autograd.Value

	// Last is the final RMSNorm of the last block's output. This is what
	// Flux conditions on.
	Last *autograd.Value
}

// Build makes the graph of the model applied to batch sequences of seqLen
// tokens. There's no attention mask: like ComfyUI for Flux, padding tokens
// are attended to.
func (m *Model) Build(batch, seqLen int) *Graph {
	cfg := m.Config
	g := &Graph{
		Batch:  batch,
		SeqLen: seqLen,
		Tokens: autograd.Concrete(array.MakeAF32(batch, seqLen)),
	}

	// The position bias (Heads, T, T), shared by all blocks: look up each
	// (query, key) pair's bucket, then move heads to the front.
	buckets := array.MakeAF32(seqLen, seqLen)
	for i := range seqLen {
		for j := range seqLen {
			buckets.V[i*seqLen+j] = float32(RelativePositionBucket(j-i, cfg.NumBuckets, cfg.MaxDistance))
		}
	}
	bias := autograd.Permute(autograd.EmbeddingFrom(autograd.Concrete(buckets), m.RelativeBias), 2, 0, 1)

	x := autograd.EmbeddingFrom(g.Tokens, m.Embedding)
	g.Hidden = append(g.Hidden, x)
	linear := func(x, w *autograd.Value) *autograd.Value { return autograd.Linear(x, w, nil) }
	for _, b := range m.Blocks {
		h := autograd.RMSNorm(x, b.AttnNorm, cfg.Eps)
		// T5 doesn't scale attention scores by 1/sqrt(HeadDim).
		attn := autograd.Attention(linear(h, b.Q), linear(h, b.K), linear(h, b.V), cfg.Heads, 1, bias)
		x = autograd.Add(x, linear(attn, b.O))

		h = autograd.RMSNorm(x, b.FFNorm, cfg.Eps)
		gated := autograd.Mul(autograd.Activate(cfg.Activation, linear(h, b.WI0)), linear(h, b.WI1))
		x = autograd.Add(x, linear(gated, b.WO))
		g.Hidden = append(g.Hidden, x)
	}
	g.Last = autograd.RMSNorm(x, m.FinalNorm, cfg.Eps)
	return g
}

// SetTokens uploads a batch of token sequences (as from
// sentencepiece.Tokenizer.EncodeFlux) into the graph's input, allocating it
// on acc if needed.
func (g *Graph) SetTokens(acc toolbox.Accelerator, tokens [][]int) error {
	if len(tokens) != g.Batch {
		return fmt.Errorf("t5: got %d sequences, graph has batch size %d", len(tokens), g.Batch)
	}
	ids := array.MakeAF32(g.Batch, g.SeqLen)
	for b, seq := range tokens {
		if len(seq) != g.SeqLen {
			return fmt.Errorf("t5: sequence %d has %d tokens, graph has %d", b, len(seq), g.SeqLen)
		}
		for t, id := range seq {
			ids.V[b*g.SeqLen+t] = float32(id)
		}
	}
	return g.Tokens.Set(acc, ids)
}
