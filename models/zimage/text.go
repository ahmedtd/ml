package zimage

import (
	"fmt"
	"os"
	"slices"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/comfy"
	"github.com/ahmedtd/ml/models/qwen3"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// TextEncoder turns prompts into what the DiT is conditioned on.
type TextEncoder struct {
	enc *qwen3.Model
}

// LoadTextEncoder loads the text encoder, all but the last layer of
// Qwen3-4B, onto acc, where it needs about 8 GB. path is a directory of
// Qwen3-4B as Hugging Face has it: the text_encoder directory of
// Tongyi-MAI/Z-Image-Turbo, or Qwen/Qwen3-4B (see qwen3.DefaultDir). Or it's
// a safetensors file of its weights, such as ComfyUI's qwen_3_4b.safetensors.
func LoadTextEncoder(acc toolbox.Accelerator, path string) (*TextEncoder, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if st.IsDir() {
		cfg, err := qwen3.LoadConfig(path)
		if err != nil {
			return nil, err
		}
		if cfg != qwen3.Qwen3_4B {
			return nil, fmt.Errorf("%s isn't Qwen3-4B, which Z-Image's text encoder is", path)
		}
	}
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
