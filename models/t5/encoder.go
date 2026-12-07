package t5

import (
	"fmt"
	"sync"

	"github.com/ahmedtd/ml/sentencepiece"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// Encoder runs a T5 encoder on an accelerator for inference. It owns the
// model's weights on the accelerator, and a graph for each batch shape it has
// been asked to encode. It's safe for concurrent use; calls are serialized.
type Encoder struct {
	mu     sync.Mutex
	acc    toolbox.Accelerator
	model  *Model
	tok    *sentencepiece.Tokenizer
	graphs map[[2]int]*Graph // by (batch, seqLen)
}

// NewEncoder uploads m's weights to acc and drops their host copies (9.8 GB
// for T5-XXL), so m can't be used on another accelerator afterward.
func NewEncoder(acc toolbox.Accelerator, m *Model) (*Encoder, error) {
	tok, err := sentencepiece.NewT5Tokenizer()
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

// Encode returns the output sequence, (T, Width), of a prompt tokenized with
// sentencepiece.Tokenizer.EncodeFlux (plain text, padded to at least 256
// tokens; see the flux package for ComfyUI's prompt syntax).
func (e *Encoder) Encode(prompt string) (*array.AF32, error) {
	out, err := e.EncodeTokens([][]int{e.tok.EncodeFlux(prompt)})
	if err != nil {
		return nil, err
	}
	out.Shape = out.Shape[1:]
	return out, nil
}

// EncodeTokens returns the output sequences, (len(tokens), T, Width), of
// token sequences, which must all have the same length T. There's no
// attention mask: padding tokens are attended to, as in ComfyUI.
func (e *Encoder) EncodeTokens(tokens [][]int) (*array.AF32, error) {
	if len(tokens) == 0 || len(tokens[0]) == 0 {
		return nil, fmt.Errorf("t5: nothing to encode")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.graphs == nil {
		return nil, fmt.Errorf("t5: encoder is closed")
	}
	key := [2]int{len(tokens), len(tokens[0])}
	g, ok := e.graphs[key]
	if !ok {
		g = e.model.Build(key[0], key[1])
		e.graphs[key] = g
	}
	if err := g.SetTokens(e.acc, tokens); err != nil {
		return nil, err
	}
	if err := autograd.Infer(e.acc, []*autograd.Value{g.Last}); err != nil {
		return nil, err
	}
	out := array.MakeAF32(g.Last.Shape...)
	if err := g.Last.Get(out); err != nil {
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
		autograd.Free([]*autograd.Value{g.Last})
	}
	autograd.Free(e.model.Parameters())
	e.graphs = nil
}
