// Package auto loads a chat model from a Hugging Face model directory,
// whichever of the supported architectures it is.
package auto

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/gemma4"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/qwen3"
	"github.com/ahmedtd/ml/toolbox"
)

// Options are choices about how a model runs.
type Options struct {
	// MaxContext is the most tokens of a chat, 8192 if 0.
	MaxContext int
}

// Model is a chat model on an accelerator.
type Model struct {
	*llm.ChatModel
	// Arch is the model's architecture: its config.json's model_type.
	Arch string
	// Dir is the model's directory.
	Dir string

	sampler, noThinkSampler llm.Sampler
	close                   func()
}

// Sampler returns the model's recommended sampling, with or without
// thinking. Its Rand is nil.
func (m *Model) Sampler(think bool) llm.Sampler {
	if think {
		return m.sampler
	}
	return m.noThinkSampler
}

// Close frees the model.
func (m *Model) Close() { m.close() }

// Arch returns the architecture of the model in a directory, from its
// config.json.
func Arch(dir string) (string, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return "", err
	}
	var config struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		return "", fmt.Errorf("%s: %w", filepath.Join(dir, "config.json"), err)
	}
	return config.ModelType, nil
}

// Load loads a model onto acc, to chat with: Qwen3 or Gemma 4. name is its
// directory, or its name in the Hugging Face cache (see hfhub.Resolve).
func Load(acc toolbox.Accelerator, name string, opts Options) (*Model, error) {
	dir, err := hfhub.Resolve(name)
	if err != nil {
		return nil, err
	}
	arch, err := Arch(dir)
	if err != nil {
		return nil, err
	}
	sampler, err := llm.LoadSampler(dir)
	if err != nil {
		return nil, err
	}
	if opts.MaxContext == 0 {
		opts.MaxContext = 8192
	}
	m := &Model{Arch: arch, Dir: dir, sampler: sampler, noThinkSampler: sampler}

	switch arch {
	case "qwen3":
		cfg, err := qwen3.LoadConfig(dir)
		if err != nil {
			return nil, err
		}
		cfg.MaxContext = opts.MaxContext
		tok, err := bpe.NewQwenTokenizer()
		if err != nil {
			return nil, err
		}
		q, err := qwen3.Load(acc, dir, cfg)
		if err != nil {
			return nil, err
		}
		if m.ChatModel, err = qwen3.NewChat(q, tok); err != nil {
			q.Close()
			return nil, err
		}
		m.noThinkSampler, m.close = qwen3.NoThinkSampler, q.Close

	case "gemma4_unified":
		tok, err := bpe.LoadGemmaTokenizer(filepath.Join(dir, "tokenizer.json"))
		if err != nil {
			return nil, err
		}
		g, err := gemma4.Load(acc, dir, gemma4.Options{MaxContext: opts.MaxContext})
		if err != nil {
			return nil, err
		}
		if m.ChatModel, err = gemma4.NewChat(g, tok); err != nil {
			g.Close()
			return nil, err
		}
		m.close = g.Close

	default:
		return nil, fmt.Errorf("%s: model_type %q isn't supported; qwen3 and gemma4_unified are", dir, arch)
	}
	return m, nil
}
