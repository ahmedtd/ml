// Package clip implements the text encoder of OpenAI's CLIP, as used by
// Stable Diffusion and Flux (CLIP-L, openai/clip-vit-large-patch14), on top
// of toolbox/autograd.
//
// Flux uses only the pooled output: the final hidden state of the first end
// token, after the final LayerNorm, without CLIP's text projection.
package clip

import (
	"fmt"
	"math"
	"slices"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// Config is the shape of a CLIP text encoder.
type Config struct {
	VocabSize  int
	Context    int // number of learned positions
	Width      int
	Heads      int
	Layers     int
	MLP        int // hidden size of each layer's MLP
	Activation act.Activation
	Eps        float32 // LayerNorm epsilon
	EndToken   int     // the pooled output is taken at its first occurrence
}

// CLIPL is the configuration of CLIP ViT-L/14's text encoder (clip_l.safetensors).
var CLIPL = Config{
	VocabSize:  49408,
	Context:    bpe.CLIPContextLength,
	Width:      768,
	Heads:      12,
	Layers:     12,
	MLP:        3072,
	Activation: act.QuickGELU,
	Eps:        1e-5,
	EndToken:   bpe.CLIPEndOfText,
}

// Linear is a dense layer's weights, in PyTorch's layout: W is (out, in).
type Linear struct {
	W, B *autograd.Value
}

// LayerNorm is a LayerNorm's affine weights.
type LayerNorm struct {
	W, B *autograd.Value
}

// Layer is one pre-LN transformer encoder layer.
type Layer struct {
	LN1        LayerNorm
	Q, K, V, O Linear
	LN2        LayerNorm
	FC1, FC2   Linear
}

// Model holds the weights of a CLIP text encoder. They are Concrete
// (frozen) values; set Trainable on the ones from Parameters to finetune.
type Model struct {
	Config            Config
	TokenEmbedding    *autograd.Value // (VocabSize, Width)
	PositionEmbedding *autograd.Value // (Context, Width)
	Layers            []Layer
	FinalLN           LayerNorm
}

// Parameters returns every weight of the model.
func (m *Model) Parameters() []*autograd.Value {
	ps := []*autograd.Value{m.TokenEmbedding, m.PositionEmbedding, m.FinalLN.W, m.FinalLN.B}
	for _, l := range m.Layers {
		for _, lin := range []Linear{l.Q, l.K, l.V, l.O, l.FC1, l.FC2} {
			ps = append(ps, lin.W, lin.B)
		}
		ps = append(ps, l.LN1.W, l.LN1.B, l.LN2.W, l.LN2.B)
	}
	return ps
}

// Load reads a model from a checkpoint with HF CLIPTextModel tensor names
// (text_model.embeddings.token_embedding.weight, ...), such as
// clip_l.safetensors. Weights are converted to float32. Tensors that the
// model doesn't use (text_projection) are ignored.
func Load(f *array.SafeTensorsFile, cfg Config) (*Model, error) {
	l := loader{f: f}
	const p = "text_model."
	m := &Model{
		Config:            cfg,
		TokenEmbedding:    l.get(p+"embeddings.token_embedding.weight", cfg.VocabSize, cfg.Width),
		PositionEmbedding: l.get(p+"embeddings.position_embedding.weight", cfg.Context, cfg.Width),
		FinalLN:           l.layerNorm(p+"final_layer_norm", cfg.Width),
	}
	for i := range cfg.Layers {
		lp := fmt.Sprintf("%sencoder.layers.%d.", p, i)
		m.Layers = append(m.Layers, Layer{
			LN1: l.layerNorm(lp+"layer_norm1", cfg.Width),
			Q:   l.linear(lp+"self_attn.q_proj", cfg.Width, cfg.Width),
			K:   l.linear(lp+"self_attn.k_proj", cfg.Width, cfg.Width),
			V:   l.linear(lp+"self_attn.v_proj", cfg.Width, cfg.Width),
			O:   l.linear(lp+"self_attn.out_proj", cfg.Width, cfg.Width),
			LN2: l.layerNorm(lp+"layer_norm2", cfg.Width),
			FC1: l.linear(lp+"mlp.fc1", cfg.Width, cfg.MLP),
			FC2: l.linear(lp+"mlp.fc2", cfg.MLP, cfg.Width),
		})
	}
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}

// loader reads tensors, remembering the first error.
type loader struct {
	f   *array.SafeTensorsFile
	err error
}

func (l *loader) get(name string, shape ...int) *autograd.Value {
	if l.err != nil {
		return nil
	}
	a, err := l.f.ReadAF32(name)
	if err != nil {
		l.err = err
		return nil
	}
	if !slices.Equal(a.Shape, shape) {
		l.err = fmt.Errorf("tensor %q has shape %v, want %v", name, a.Shape, shape)
		return nil
	}
	return autograd.Concrete(a)
}

func (l *loader) linear(prefix string, in, out int) Linear {
	return Linear{W: l.get(prefix+".weight", out, in), B: l.get(prefix+".bias", out)}
}

func (l *loader) layerNorm(prefix string, n int) LayerNorm {
	return LayerNorm{W: l.get(prefix+".weight", n), B: l.get(prefix+".bias", n)}
}

// Graph is the computation graph of a model applied to a fixed-size batch of
// token sequences. Feed it with SetTokens, then evaluate the outputs you
// need with autograd.ForwardEvaluate.
type Graph struct {
	Batch, SeqLen int
	endToken      int

	// Tokens (Batch, SeqLen) holds the token ids, and PoolIndex (Batch) the
	// row of each sequence's pooled token in the flattened (Batch*SeqLen)
	// hidden states. SetTokens fills both.
	Tokens, PoolIndex *autograd.Value

	// Hidden[0] is the embedding output and Hidden[i] the output of layer
	// i-1, each (Batch, SeqLen, Width) and before the final LayerNorm.
	Hidden []*autograd.Value

	// Last is the final LayerNorm of the last layer's output, (Batch,
	// SeqLen, Width).
	Last *autograd.Value

	// Pooled is Last at each sequence's first end token, (Batch, Width).
	// This is what Flux conditions on.
	Pooled *autograd.Value
}

// Build makes the graph of the model applied to batch sequences of seqLen
// tokens (at most Config.Context). The graph shares the model's weights, so
// several graphs (say, for different batch sizes) can use one model, as long
// as they run on the same accelerator.
func (m *Model) Build(batch, seqLen int) *Graph {
	cfg := m.Config
	if seqLen < 1 || seqLen > cfg.Context {
		panic(fmt.Sprintf("clip: sequence length %d not in [1, %d]", seqLen, cfg.Context))
	}
	g := &Graph{
		Batch:     batch,
		SeqLen:    seqLen,
		endToken:  cfg.EndToken,
		Tokens:    autograd.Concrete(array.MakeAF32(batch, seqLen)),
		PoolIndex: autograd.Concrete(array.MakeAF32(batch)),
	}

	positions := array.MakeAF32(seqLen)
	for i := range positions.V {
		positions.V[i] = float32(i)
	}
	x := autograd.Add(
		autograd.EmbeddingFrom(g.Tokens, m.TokenEmbedding),
		autograd.EmbeddingFrom(autograd.Concrete(positions), m.PositionEmbedding),
	)
	g.Hidden = append(g.Hidden, x)

	mask := autograd.CausalMask(seqLen)
	scale := float32(1 / math.Sqrt(float64(cfg.Width/cfg.Heads)))
	for _, l := range m.Layers {
		h := autograd.LayerNorm(x, l.LN1.W, l.LN1.B, cfg.Eps)
		attn := autograd.Attention(l.Q.apply(h), l.K.apply(h), l.V.apply(h), cfg.Heads, scale, mask)
		x = autograd.Add(x, l.O.apply(attn))

		h = autograd.LayerNorm(x, l.LN2.W, l.LN2.B, cfg.Eps)
		x = autograd.Add(x, l.FC2.apply(autograd.Activate(cfg.Activation, l.FC1.apply(h))))
		g.Hidden = append(g.Hidden, x)
	}

	g.Last = autograd.LayerNorm(x, m.FinalLN.W, m.FinalLN.B, cfg.Eps)
	g.Pooled = autograd.EmbeddingFrom(g.PoolIndex, autograd.Reshape(g.Last, batch*seqLen, cfg.Width))
	return g
}

func (l Linear) apply(x *autograd.Value) *autograd.Value {
	return autograd.Linear(x, l.W, l.B)
}

// SetTokens uploads a batch of token sequences (as from
// bpe.CLIPTokenizer.EncodeContext) into the graph's inputs, allocating the
// graph on acc if needed. Each sequence is pooled at its first end token, or
// at its last token if it has none.
func (g *Graph) SetTokens(acc toolbox.Accelerator, tokens [][]int) error {
	if len(tokens) != g.Batch {
		return fmt.Errorf("clip: got %d sequences, graph has batch size %d", len(tokens), g.Batch)
	}
	ids := array.MakeAF32(g.Batch, g.SeqLen)
	pool := array.MakeAF32(g.Batch)
	for b, seq := range tokens {
		if len(seq) != g.SeqLen {
			return fmt.Errorf("clip: sequence %d has %d tokens, graph has %d", b, len(seq), g.SeqLen)
		}
		end := slices.Index(seq, g.endToken)
		if end < 0 {
			end = g.SeqLen - 1
		}
		for t, id := range seq {
			ids.V[b*g.SeqLen+t] = float32(id)
		}
		pool.V[b] = float32(b*g.SeqLen + end)
	}
	if err := g.Tokens.Set(acc, ids); err != nil {
		return err
	}
	return g.PoolIndex.Set(acc, pool)
}
