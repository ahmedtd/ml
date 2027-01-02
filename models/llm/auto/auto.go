// Package auto loads a chat model from a Hugging Face model directory, or from
// a GGUF file, whichever of the supported architectures it is.
package auto

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/gemma4"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/qwen3"
	"github.com/ahmedtd/ml/models/qwen4"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/gguf"
)

// Options are choices about how a model runs.
type Options struct {
	// MaxContext is the most tokens of a chat, 8192 if 0, or as many as the
	// model is made for if it's more than that, or LongestContext.
	MaxContext int
	// FP32 runs prompts in float32 even on an accelerator with fast bf16
	// matrix hardware (see llm.PromptBF16).
	FP32 bool
}

// LongestContext is the Options.MaxContext that is as many tokens as the model
// is made for.  Memory for them is only taken as a chat gets longer.
const LongestContext = -1

// maxContext returns the most tokens for a model that's made for longest, or 0
// if that isn't known.
func (o Options) maxContext(longest int) (int, error) {
	n := o.MaxContext
	switch {
	case n == 0:
		n = 8192
	case n < 0 && longest <= 0:
		return 0, errors.New("the model doesn't say how long its context can be")
	case n < 0:
		n = longest
	}
	if longest > 0 {
		n = min(n, longest)
	}
	return n, nil
}

// longestContext reads how many tokens the model in a directory is made for from
// its config.json, or returns 0.
func longestContext(dir string) (int, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return 0, err
	}
	type lengths struct {
		Max int `json:"max_position_embeddings"`
	}
	var config struct {
		lengths
		// Of a model that sees images, too.
		Text lengths `json:"text_config"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		return 0, fmt.Errorf("%s: %w", filepath.Join(dir, "config.json"), err)
	}
	return max(config.Max, config.Text.Max), nil
}

// Model is a chat model on an accelerator.
type Model struct {
	*llm.ChatModel
	// Arch is the model's architecture: its config.json's model_type, or
	// its GGUF file's general.architecture.
	Arch string
	// Dir is the model's directory, or its GGUF file.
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
func (m *Model) Close() {
	m.Reset()
	m.close()
}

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

// Load loads a model onto acc, to chat with: Qwen3, Qwen4 or Gemma 4. name is its
// directory, or its name in the Hugging Face cache (see hfhub.Resolve), which
// may be written with an "hf:" prefix.  It can also be a GGUF file's path, or
// its name in the cache (see hfhub.File and LoadGGUF).
func Load(acc toolbox.Accelerator, name string, opts Options) (*Model, error) {
	name = strings.TrimPrefix(name, "hf:")
	if isGGUF(name) {
		path, err := hfhub.File(name)
		if err != nil {
			return nil, err
		}
		return LoadGGUF(acc, path, opts)
	}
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
	longest, err := longestContext(dir)
	if err != nil {
		return nil, err
	}
	if opts.MaxContext, err = opts.maxContext(longest); err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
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
		cfg.FP32 = opts.FP32
		q, err := qwen3.Load(acc, dir, cfg)
		if err != nil {
			return nil, err
		}
		if m.ChatModel, err = qwen3.NewChat(q, tok); err != nil {
			q.Close()
			return nil, err
		}
		m.noThinkSampler, m.close = qwen3.NoThinkSampler, q.Close

	case "qwen4_moe":
		cfg, err := qwen4.LoadConfig(dir)
		if err != nil {
			return nil, err
		}
		tok, err := qwen4.LoadTokenizer(dir)
		if err != nil {
			return nil, err
		}
		q, err := qwen4.Load(acc, dir, cfg, qwen4.Options{MaxContext: opts.MaxContext, FP32: opts.FP32})
		if err != nil {
			return nil, err
		}
		if m.ChatModel, err = qwen4.NewChat(q, tok); err != nil {
			q.Close()
			return nil, err
		}
		m.noThinkSampler, m.close = qwen4.NoThinkSampler, q.Close

	case "gemma4_unified":
		tok, err := bpe.LoadGemmaTokenizer(filepath.Join(dir, "tokenizer.json"))
		if err != nil {
			return nil, err
		}
		g, err := gemma4.Load(acc, dir, gemma4.Options{MaxContext: opts.MaxContext, FP32: opts.FP32})
		if err != nil {
			return nil, err
		}
		if m.ChatModel, err = gemma4.NewChat(g, tok); err != nil {
			g.Close()
			return nil, err
		}
		m.close = g.Close

	default:
		return nil, fmt.Errorf("%s: model_type %q isn't supported; qwen3, qwen4_moe and gemma4_unified are", dir, arch)
	}
	return m, nil
}

// isGGUF reports whether a model's name is a GGUF file's.
func isGGUF(name string) bool { return strings.HasSuffix(name, ".gguf") }

// LoadGGUF loads a model from a GGUF file, as llama.cpp converts them.  Only
// Gemma 4 is supported, and its chat template is taken to be Gemma 4's own.
// The sampler is the one that the file recommends, or else Gemma 4's, with
// thinking or without.  The model sees images if there's a vision projector
// next to the file (see projector).
func LoadGGUF(acc toolbox.Accelerator, path string, opts Options) (*Model, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if err := checkGGUF(f); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	arch, _ := f.String("general.architecture")
	tok, _, err := gemma4.TokenizerGGUF(f)
	chatTemplate, _ := f.String("tokenizer.chat_template")
	longest, _ := f.Int(arch + ".context_length")
	sampler := ggufSampler(f)
	f.Close()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if opts.MaxContext, err = opts.maxContext(longest); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	format, err := gemma4.ChatFormat(tok)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	// A file's template may have thinking turned off for good.
	thinks := strings.Contains(chatTemplate, "enable_thinking")
	format.Render = func(msgs []llm.Message, tools []llm.ToolSpec, think bool) (string, error) {
		return gemma4.RenderChat(msgs, tools, think && thinks)
	}

	g, err := gemma4.LoadGGUF(acc, path, gemma4.Options{MaxContext: opts.MaxContext, Projector: projector(path), FP32: opts.FP32})
	if err != nil {
		return nil, err
	}
	if v := g.Vision(); v != nil {
		format.ImageToken = v.ImageToken
	}
	return &Model{
		ChatModel: llm.NewChatModel(g, format),
		Arch:      arch,
		Dir:       path,
		sampler:   sampler, noThinkSampler: sampler,
		close: g.Close,
	}, nil
}

// checkGGUF returns an error if LoadGGUF can't load f.
func checkGGUF(f *gguf.File) error {
	if arch, _ := f.String("general.architecture"); arch != "gemma4" {
		return fmt.Errorf("architecture %q isn't supported in GGUF files; gemma4 is", arch)
	}
	return gemma4.CheckGGUF(f)
}

// projector returns the vision projector that's in the same directory as a GGUF
// file, named as Hugging Face's repositories of GGUF files name them, or "" if
// there's none.
func projector(path string) string {
	for _, format := range []string{"F16", "BF16", "F32"} {
		p := filepath.Join(filepath.Dir(path), "mmproj-"+format+".gguf")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// ggufSampler returns the sampling that a GGUF file recommends.  What it leaves
// out is as Gemma 4's generation_config.json has it.
func ggufSampler(f *gguf.File) llm.Sampler {
	s := llm.Sampler{Temperature: 1, TopK: 64, TopP: 0.95}
	// They're float32 in the file, which 0.95 isn't exactly.
	round := func(x float64) float64 { return math.Round(x*1e6) / 1e6 }
	if x, ok := f.Float("general.sampling.temp"); ok {
		s.Temperature = round(x)
	}
	if n, ok := f.Int("general.sampling.top_k"); ok {
		s.TopK = n
	}
	if x, ok := f.Float("general.sampling.top_p"); ok {
		s.TopP = round(x)
	}
	return s
}
