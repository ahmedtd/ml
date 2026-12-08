// Package flux runs Black Forest Labs' Flux image models as ComfyUI does:
// the text conditioning (TextEncoders, ComfyUI's CLIPTextEncodeFlux), the
// diffusion transformer (DiT), the sampling schedule and Euler sampler
// (Sigmas, SampleEuler), and the VAE decoder (VAE). See cmd/flux-generate
// for them put together.
package flux

import (
	"fmt"
	"os"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/clip"
	"github.com/ahmedtd/ml/models/comfy"
	"github.com/ahmedtd/ml/models/t5"
	"github.com/ahmedtd/ml/sentencepiece"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// Conditioning is what Flux's diffusion model is conditioned on.
type Conditioning struct {
	// Txt is T5-XXL's output sequence, (T, 4096) with T ≥ 256, for Flux's
	// txt_in.
	Txt *array.AF32

	// Vec is CLIP-L's pooled output, (768), for Flux's vector_in.
	Vec *array.AF32

	// Guidance is the distilled guidance scale, for Flux's guidance_in
	// (Flux-dev; Flux-schnell ignores it).
	Guidance float32
}

// TextEncoders computes Flux conditioning with CLIP-L and T5-XXL, exactly as
// ComfyUI's CLIPTextEncodeFlux node does, including ComfyUI's prompt
// syntax: "(text)" and "(text:1.3)" weight parts of the prompt, and "\(" is
// a literal parenthesis. See package comfy.
type TextEncoders struct {
	CLIP *clip.Encoder
	T5   *t5.Encoder

	clipCfg, t5Cfg comfy.TokenizerConfig
}

// NewTextEncoders combines CLIP-L and T5-XXL encoders. It takes ownership of
// them: Close closes them.
func NewTextEncoders(clipEnc *clip.Encoder, t5Enc *t5.Encoder) (*TextEncoders, error) {
	ct, err := bpe.NewCLIPTokenizer()
	if err != nil {
		return nil, err
	}
	tt, err := sentencepiece.NewT5Tokenizer()
	if err != nil {
		return nil, err
	}
	return &TextEncoders{
		CLIP: clipEnc,
		T5:   t5Enc,
		// As ComfyUI's SDTokenizer and Flux T5XXLTokenizer are configured.
		clipCfg: comfy.TokenizerConfig{
			Encode:         ct.Encode,
			Start:          bpe.CLIPStartOfText,
			End:            bpe.CLIPEndOfText,
			Pad:            bpe.CLIPEndOfText,
			MaxLength:      bpe.CLIPContextLength,
			PadToMaxLength: true,
		},
		t5Cfg: comfy.TokenizerConfig{
			Encode:    tt.Encode,
			Start:     -1,
			End:       sentencepiece.T5EndOfText,
			Pad:       sentencepiece.T5Pad,
			MaxLength: 99999999,
			MinLength: sentencepiece.T5FluxLength,
		},
	}, nil
}

// LoadTextEncoders loads clip_l.safetensors and t5xxl_fp16.safetensors (or
// equivalents) onto acc. T5-XXL takes about 9.2 GiB of accelerator memory.
// Any changes that loras make to CLIP-L are applied.
func LoadTextEncoders(acc toolbox.Accelerator, clipPath, t5Path string, loras ...*LoRA) (*TextEncoders, error) {
	clipEnc, err := loadCLIP(acc, clipPath, loras)
	if err != nil {
		return nil, err
	}
	t5Enc, err := loadT5(acc, t5Path)
	if err != nil {
		clipEnc.Close()
		return nil, err
	}
	e, err := NewTextEncoders(clipEnc, t5Enc)
	if err != nil {
		clipEnc.Close()
		t5Enc.Close()
		return nil, err
	}
	return e, nil
}

func openSafeTensors(path string) (*os.File, *array.SafeTensorsFile, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	f, err := array.OpenSafeTensors(fh)
	if err != nil {
		fh.Close()
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return fh, f, nil
}

func loadCLIP(acc toolbox.Accelerator, path string, loras []*LoRA) (*clip.Encoder, error) {
	fh, f, err := openSafeTensors(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	m, err := clip.Load(f, clip.CLIPL)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	for _, l := range loras {
		if err := l.applyCLIP(m); err != nil {
			return nil, err
		}
	}
	return clip.NewEncoder(acc, m)
}

func loadT5(acc toolbox.Accelerator, path string) (*t5.Encoder, error) {
	f, err := array.MapSafeTensors(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() // NewEncoder drops its views of it
	m, err := t5.LoadMapped(f, t5.XXL)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return t5.NewEncoder(acc, m)
}

// Encode computes the conditioning for a CLIP-L prompt and a T5-XXL prompt
// (usually the same text), as CLIPTextEncodeFlux does.
//
// CLIP-L contributes only its pooled output, of the first 77-token chunk of
// clipPrompt, which ComfyUI doesn't weight. T5-XXL's output is weighted:
// each weighted token's output is moved away from the empty prompt's output
// by its weight, which takes a second sequence through T5.
func (e *TextEncoders) Encode(clipPrompt, t5Prompt string, guidance float32) (*Conditioning, error) {
	clipChunks, err := comfy.Tokenize(clipPrompt, e.clipCfg)
	if err != nil {
		return nil, err
	}
	vec, err := e.CLIP.EncodeTokens([][]int{comfy.IDs(clipChunks[0])})
	if err != nil {
		return nil, err
	}
	vec.Shape = vec.Shape[1:]

	t5Chunks, err := comfy.Tokenize(t5Prompt, e.t5Cfg)
	if err != nil {
		return nil, err
	}
	if len(t5Chunks) != 1 {
		return nil, fmt.Errorf("flux: T5 prompt split into %d chunks", len(t5Chunks))
	}
	chunk := t5Chunks[0]
	batch := [][]int{comfy.IDs(chunk)}
	weighted := comfy.HasWeights(t5Chunks)
	if weighted {
		batch = append(batch, comfy.EmptyTokens(e.t5Cfg, len(chunk)))
	}
	out, err := e.T5.EncodeTokens(batch)
	if err != nil {
		return nil, err
	}
	T, width := out.Shape[1], out.Shape[2]
	txt := &array.AF32{V: out.V[:T*width], Shape: []int{T, width}}
	if weighted {
		comfy.ApplyWeights(txt.V, out.V[T*width:], chunk, width)
	}
	return &Conditioning{Txt: txt, Vec: vec, Guidance: guidance}, nil
}

// Close releases both encoders.
func (e *TextEncoders) Close() {
	e.CLIP.Close()
	e.T5.Close()
}
