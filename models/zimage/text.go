package zimage

import (
	"fmt"
	"slices"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/comfy"
	"github.com/ahmedtd/ml/models/qwen3"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// TextEncoder turns prompts into what the DiT is conditioned on.
type TextEncoder struct {
	enc *qwen3.Encoder
}

// LoadTextEncoder loads Qwen3-4B (qwen_3_4b.safetensors) onto acc, where it
// needs about 8 GB.
func LoadTextEncoder(acc toolbox.Accelerator, path string) (*TextEncoder, error) {
	enc, err := qwen3.Load(acc, path, qwen3.ZImage)
	if err != nil {
		return nil, err
	}
	return &TextEncoder{enc}, nil
}

// Close frees the encoder's memory on the accelerator.
func (e *TextEncoder) Close() { e.enc.Close() }

// Encode returns the encoding of a prompt, (T, 2560), as ComfyUI's
// CLIPTextEncode computes it. Z-Image doesn't support weights, so parentheses in
// the prompt are just text.
func (e *TextEncoder) Encode(prompt string) (*array.AF32, error) {
	tokens, err := promptTokens(prompt)
	if err != nil {
		return nil, err
	}
	return e.enc.Encode(tokens)
}

// promptTokens tokenizes a prompt as a message in a chat.
func promptTokens(prompt string) ([]int, error) {
	tok, err := bpe.NewQwenTokenizer()
	if err != nil {
		return nil, err
	}
	text, err := comfy.Unweighted(prompt)
	if err != nil {
		return nil, err
	}
	tokens := tok.Encode("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")
	if slices.Contains(tokens, bpe.QwenEndOfText) {
		// ComfyUI takes it for padding, and masks out what follows.
		return nil, fmt.Errorf("the prompt can't contain <|endoftext|>")
	}
	return tokens, nil
}
