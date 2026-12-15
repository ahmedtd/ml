package mossimage

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/qwen35"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// MaxPromptTokens is the most tokens a formatted prompt may have: the
// pipeline's max_sequence_length.
const MaxPromptTokens = 4096

// TextEncoder turns prompts into what the DiT is conditioned on: the hidden
// states of Qwen3.5-9B's text model, (T, 4096), for the prompt as a user's
// message in a chat, with the assistant starting to think.
type TextEncoder struct {
	enc *qwen35.Model
	tok *bpe.QwenTokenizer
}

// LoadTextEncoder loads the text encoder onto acc, from which its layers are
// streamed (see qwen35.Load), and its tokenizer. textEncoder is the release's
// text_encoder directory, or Qwen/Qwen3.5-9B's, and tokenizer is a
// tokenizer.json: the release's tokenizer/tokenizer.json, or Qwen3.5's.
func LoadTextEncoder(acc toolbox.Accelerator, textEncoder, tokenizer string) (*TextEncoder, error) {
	if st, err := os.Stat(textEncoder); err != nil {
		return nil, err
	} else if st.IsDir() {
		cfg, err := qwen35.LoadConfig(textEncoder)
		if err != nil {
			return nil, err
		}
		if !cfg.Equal(qwen35.Qwen3_5_9B) {
			return nil, fmt.Errorf("%s isn't Qwen3.5-9B, which MOSS-Image's text encoder is", textEncoder)
		}
	}
	tok, err := bpe.LoadQwenTokenizer(tokenizer)
	if err != nil {
		return nil, err
	}
	enc, err := qwen35.Load(acc, textEncoder, qwen35.Qwen3_5_9B)
	if err != nil {
		return nil, err
	}
	return &TextEncoder{enc: enc, tok: tok}, nil
}

// TokenizerPath returns the tokenizer.json of a release's directory, or of a
// text encoder's.
func TokenizerPath(dir string) string {
	for _, p := range []string{filepath.Join(dir, "tokenizer", "tokenizer.json"), filepath.Join(dir, "tokenizer.json")} {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return filepath.Join(dir, "tokenizer", "tokenizer.json")
}

// Close frees the encoder's memory on the accelerator.
func (e *TextEncoder) Close() { e.enc.Close() }

// Encode returns the encodings of the prompts, each (T, 4096), as the
// pipeline's encode_prompt computes them. They run through the model
// together, so that its weights are streamed once.
func (e *TextEncoder) Encode(prompts ...string) ([]*array.AF32, error) {
	var seqs [][]int
	for _, p := range prompts {
		tokens := promptTokens(e.tok, p)
		if len(tokens) > MaxPromptTokens {
			return nil, fmt.Errorf("the prompt is %d tokens; the most is %d", len(tokens), MaxPromptTokens)
		}
		seqs = append(seqs, tokens)
	}
	return e.enc.Encode(seqs...)
}

// FormatPrompt formats a prompt as the release's chat template does: as a
// user's message, followed by the start of the assistant's reply, thinking.
func FormatPrompt(prompt string) string {
	return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
}

func promptTokens(tok *bpe.QwenTokenizer, prompt string) []int {
	return tok.Encode(FormatPrompt(prompt))
}
