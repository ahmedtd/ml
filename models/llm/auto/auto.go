// Package auto loads a chat model from a Hugging Face model directory, or
// from Ollama's store, whichever of the supported architectures it is.
package auto

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/gemma4"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/ollama"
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
// may be written with an "hf:" prefix, or "ollama:" and its name in Ollama's
// store (see LoadOllama).
func Load(acc toolbox.Accelerator, name string, opts Options) (*Model, error) {
	if rest, ok := strings.CutPrefix(name, "ollama:"); ok {
		return LoadOllama(acc, rest, opts)
	}
	name = strings.TrimPrefix(name, "hf:")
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

// LoadOllama loads a model from Ollama's store, by its name there, such as
// "gemma4:12b" (see ollama.ParseName).  Only Gemma 4
// is supported.  The model chats as it does in Ollama: its system prompt, stop
// strings and sampling parameters are its Modelfile's, and its chat template
// is the one Ollama would choose (see ollama.Model.PrefersGGUFTemplate):
// the Modelfile's, or the GGUF file's, which is taken to be Gemma 4's own.
// The sampler is the same with thinking or without.  It sees images if
// the model has a vision projector and Gemma 4's own template.
func LoadOllama(acc toolbox.Accelerator, name string, opts Options) (*Model, error) {
	om, err := ollama.Find(name)
	if err != nil {
		return nil, err
	}
	f, err := gguf.Open(om.Weights)
	if err != nil {
		return nil, err
	}
	arch, _ := f.String("general.architecture")
	if arch != "gemma4" {
		f.Close()
		return nil, fmt.Errorf("%s (%s): architecture %q isn't supported; gemma4 is", om.Name, om.Weights, arch)
	}
	tok, bos, err := gemma4.TokenizerGGUF(f)
	chatTemplate, _ := f.String("tokenizer.chat_template")
	longest, _ := f.Int(arch + ".context_length")
	f.Close()
	if err != nil {
		return nil, fmt.Errorf("%s (%s): %w", om.Name, om.Weights, err)
	}
	var render func([]llm.Message, []llm.ToolSpec, bool) (string, error)
	tools, images := true, true
	if om.PrefersGGUFTemplate(chatTemplate) {
		// Gemma 4's template, which RenderChat implements, though a
		// GGUF's may have thinking turned off for good.
		thinks := strings.Contains(chatTemplate, "enable_thinking")
		render = func(msgs []llm.Message, tools []llm.ToolSpec, think bool) (string, error) {
			return gemma4.RenderChat(om.WithSystem(msgs), tools, think && thinks)
		}
	} else {
		tmpl, err := om.ChatTemplate()
		if err != nil {
			return nil, err
		}
		// Ollama's templates leave <bos> to the tokenizer, as
		// llama.cpp's add_bos_token says.  Tools aren't supported in
		// them, or images.
		tools, images = false, false
		render = func(msgs []llm.Message, _ []llm.ToolSpec, think bool) (string, error) {
			s, err := tmpl.Render(msgs, think)
			return bos + s, err
		}
	}
	sampler, err := ollamaSampler(om.Params)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", om.Name, err)
	}
	if opts.MaxContext, err = opts.maxContext(longest); err != nil {
		return nil, fmt.Errorf("%s: %w", om.Name, err)
	}

	g, err := gemma4.LoadGGUF(acc, om.Weights, gemma4.Options{MaxContext: opts.MaxContext, Projector: om.Projector, FP32: opts.FP32})
	if err != nil {
		return nil, err
	}
	format, err := gemma4.ChatFormat(tok)
	if err != nil {
		g.Close()
		return nil, err
	}
	format.Render = render
	if !tools {
		format.Tools = nil
	}
	if v := g.Vision(); v != nil && images {
		format.ImageToken = v.ImageToken
	}
	for _, stop := range om.Params.Stop {
		id, ok := tok.Token(stop)
		if !ok {
			g.Close()
			return nil, fmt.Errorf("%s: stop string %q isn't a token; only tokens are supported", om.Name, stop)
		}
		format.Stop = append(format.Stop, id)
	}
	return &Model{
		ChatModel: llm.NewChatModel(g, format),
		Arch:      arch,
		Dir:       om.Weights,
		sampler:   sampler, noThinkSampler: sampler,
		close: g.Close,
	}, nil
}

// ollamaSampler returns Ollama's sampling for a model with params:
// Ollama's defaults, overridden by the model's Modelfile.  min_p and other
// samplers that Sampler doesn't have are rejected unless they're off.
func ollamaSampler(p ollama.Params) (llm.Sampler, error) {
	s := llm.Sampler{Temperature: 0.8, TopK: 40, TopP: 0.9, RepeatPenalty: 1, RepeatLastN: 64}
	if p.Temperature != nil {
		s.Temperature = *p.Temperature
	}
	if p.TopK != nil {
		s.TopK = *p.TopK
	}
	if p.TopP != nil {
		s.TopP = *p.TopP
	}
	if p.RepeatPenalty != nil {
		s.RepeatPenalty = *p.RepeatPenalty
	}
	if p.RepeatLastN != nil {
		switch n := *p.RepeatLastN; {
		case n == 0:
			s.RepeatPenalty = 1 // off, in Ollama
		default:
			s.RepeatLastN = n // -1, the whole context, as for Sampler
		}
	}
	for name, off := range map[string]float64{"min_p": 0, "typical_p": 1, "presence_penalty": 0, "frequency_penalty": 0, "mirostat": 0} {
		if v, ok := p.Other[name]; ok && v != off {
			return llm.Sampler{}, fmt.Errorf("parameter %s = %v isn't supported", name, v)
		}
	}
	return s, nil
}
