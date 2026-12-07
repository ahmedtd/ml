package clip

import (
	"fmt"
	"sync"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// Encoder runs a CLIP text encoder on an accelerator for inference. It owns
// the model's weights on the accelerator, and a graph for each batch shape it
// has been asked to encode. It's safe for concurrent use; calls are
// serialized.
type Encoder struct {
	mu     sync.Mutex
	acc    toolbox.Accelerator
	model  *Model
	tok    *bpe.CLIPTokenizer
	graphs map[[2]int]*Graph // by (batch, seqLen)
}

// NewEncoder uploads m's weights to acc and drops their host copies, so m
// can't be used on another accelerator afterward.
func NewEncoder(acc toolbox.Accelerator, m *Model) (*Encoder, error) {
	tok, err := bpe.NewCLIPTokenizer()
	if err != nil {
		return nil, err
	}
	ws := m.Parameters()
	if err := autograd.AllocateValues(acc, ws); err != nil {
		autograd.Free(ws)
		return nil, fmt.Errorf("while uploading weights: %w", err)
	}
	for _, w := range ws {
		if err := w.DropInit(); err != nil {
			return nil, err
		}
	}
	return &Encoder{acc: acc, model: m, tok: tok, graphs: map[[2]int]*Graph{}}, nil
}

// Model returns the encoder's model.
func (e *Encoder) Model() *Model { return e.model }

// Encode returns the pooled outputs, (len(prompts), Width), of prompts
// tokenized with bpe.CLIPTokenizer.EncodeContext (plain text, truncated to
// the context length; see the flux package for ComfyUI's prompt syntax).
func (e *Encoder) Encode(prompts ...string) (*array.AF32, error) {
	tokens := make([][]int, len(prompts))
	for i, p := range prompts {
		tokens[i] = e.tok.EncodeContext(p)
	}
	return e.EncodeTokens(tokens)
}

// EncodeTokens returns the pooled outputs, (len(tokens), Width), of token
// sequences, which must all have the same length (at most the context
// length). Each is pooled at its first end token.
func (e *Encoder) EncodeTokens(tokens [][]int) (*array.AF32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("clip: no sequences to encode")
	}
	seqLen := len(tokens[0])
	if seqLen < 1 || seqLen > e.model.Config.Context {
		return nil, fmt.Errorf("clip: sequence length %d not in [1, %d]", seqLen, e.model.Config.Context)
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.graphs == nil {
		return nil, fmt.Errorf("clip: encoder is closed")
	}
	key := [2]int{len(tokens), seqLen}
	g, ok := e.graphs[key]
	if !ok {
		g = e.model.Build(len(tokens), seqLen)
		e.graphs[key] = g
	}
	if err := g.SetTokens(e.acc, tokens); err != nil {
		return nil, err
	}
	if err := autograd.Infer(e.acc, []*autograd.Value{g.Pooled}); err != nil {
		return nil, err
	}
	out := array.MakeAF32(g.Pooled.Shape...)
	if err := g.Pooled.Get(out); err != nil {
		return nil, err
	}
	return out, nil
}

// Close releases everything the encoder holds on the accelerator, including
// the model's weights. The encoder and model can't be used afterward.
func (e *Encoder) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, g := range e.graphs {
		autograd.Free([]*autograd.Value{g.Pooled, g.Last})
	}
	autograd.Free(e.model.Parameters())
	e.graphs = nil
}
