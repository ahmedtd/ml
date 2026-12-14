package gemma4

import (
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/toolbox/gguf"
)

// MaxContext returns the most tokens that the context can hold.
func (m *Model) MaxContext() int { return m.opts.MaxContext }

// NewChat returns an llm.Chatter for a Gemma 4 instruction-tuned model, which
// writes its chats as Gemma's chat template does.  It takes over m's context.
func NewChat(m *Model, tok *bpe.GemmaTokenizer) (*llm.ChatModel, error) {
	format, err := ChatFormat(tok)
	if err != nil {
		return nil, err
	}
	return llm.NewChatModel(m, format), nil
}

// TokenizerGGUF reads the tokenizer from a Gemma 4 GGUF file, and returns
// it with the text that llama.cpp starts prompts with: <bos>, if the file's
// add_bos_token says so, or nothing.
func TokenizerGGUF(f *gguf.File) (tok *bpe.GemmaTokenizer, bos string, err error) {
	if model, _ := f.String("tokenizer.ggml.model"); model != "gemma4" {
		return nil, "", fmt.Errorf("tokenizer %q isn't supported; gemma4 is", model)
	}
	tokens, _ := f.KV["tokenizer.ggml.tokens"].([]string)
	merges, _ := f.KV["tokenizer.ggml.merges"].([]string)
	types, _ := f.KV["tokenizer.ggml.token_type"].([]int64)
	if tok, err = bpe.NewGemmaTokenizerGGUF(tokens, merges, types); err != nil {
		return nil, "", err
	}
	if add, _ := f.KV["tokenizer.ggml.add_bos_token"].(bool); add {
		id, ok := f.Int("tokenizer.ggml.bos_token_id")
		if !ok || id < 0 || id >= len(tokens) {
			return nil, "", fmt.Errorf("add_bos_token, but no bos_token_id")
		}
		bos = tokens[id]
	}
	return tok, bos, nil
}

// ChatFormat is how Gemma 4 writes chats.
func ChatFormat(tok *bpe.GemmaTokenizer) (llm.Format, error) {
	ids := map[string]int{}
	for _, name := range []string{"<eos>", "<turn|>", "<tool_response|>", "<|channel>", "<channel|>"} {
		id, ok := tok.Token(name)
		if !ok {
			return llm.Format{}, fmt.Errorf("gemma4: the tokenizer has no %s", name)
		}
		ids[name] = id
	}
	return llm.Format{
		Tokenizer: tok,
		// Tools is nil, so tools is always empty.
		Render: func(msgs []llm.Message, tools []llm.ToolSpec, think bool) (string, error) {
			return RenderChat(msgs, think)
		},
		// As in the model's generation_config.json.
		Stop:        []int{ids["<eos>"], ids["<turn|>"], ids["<tool_response|>"]},
		ThinkStart:  ids["<|channel>"],
		ThinkEnd:    ids["<channel|>"],
		ThinkHeader: "thought\n",
	}, nil
}

// RenderChat writes a chat as Gemma 4's chat template does, with the start of
// the model's reply, without tools.  If think is false, the reply starts
// with an empty thought, which keeps the model from thinking.
func RenderChat(msgs []llm.Message, think bool) (string, error) {
	var b strings.Builder
	b.WriteString("<bos>")
	if think || len(msgs) > 0 && msgs[0].Role == llm.System {
		b.WriteString("<|turn>system\n")
		if think {
			b.WriteString("<|think|>\n")
		}
		if len(msgs) > 0 && msgs[0].Role == llm.System {
			b.WriteString(strings.TrimSpace(msgs[0].Content))
			msgs = msgs[1:]
		}
		b.WriteString("<turn|>\n")
	}

	lastUser := -1
	for i, msg := range msgs {
		if msg.Role == llm.User {
			lastUser = i
		}
	}
	for i, msg := range msgs {
		var role string
		switch msg.Role {
		case llm.System, llm.User:
			role = string(msg.Role)
		case llm.Assistant:
			role = "model"
		default:
			return "", fmt.Errorf("gemma4: unsupported role %q", msg.Role)
		}
		// Messages from the assistant in a row are one turn.
		if !(msg.Role == llm.Assistant && i > 0 && msgs[i-1].Role == llm.Assistant) {
			b.WriteString("<|turn>" + role + "\n")
		}
		if msg.Role != llm.Assistant {
			b.WriteString(strings.TrimSpace(msg.Content) + "<turn|>\n")
			continue
		}
		if msg.Thinking != "" && i > lastUser {
			b.WriteString("<|channel>thought\n" + msg.Thinking + "\n<channel|>")
		}
		b.WriteString(stripThinking(msg.Content))
		if !(i+1 < len(msgs) && msgs[i+1].Role == llm.Assistant) {
			b.WriteString("<turn|>\n")
		}
	}

	b.WriteString("<|turn>model\n")
	if !think {
		b.WriteString("<|channel>thought\n<channel|>")
	}
	return b.String(), nil
}

// stripThinking removes the thought channels from a reply, and the space
// around it, as the chat template does for the model's earlier turns.
func stripThinking(reply string) string {
	var b strings.Builder
	for _, part := range strings.Split(reply, "<channel|>") {
		before, _, _ := strings.Cut(part, "<|channel>")
		b.WriteString(before)
	}
	return strings.TrimSpace(b.String())
}
