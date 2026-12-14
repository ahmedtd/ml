package qwen3

import (
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/llm"
)

// MaxContext returns the most tokens that the context can hold.
func (e *Model) MaxContext() int { return e.Config.maxContext() }

// NewChat returns an llm.Chatter for Qwen3, which writes its chats as Qwen3's
// chat template does. m must have Config.Head. It takes over m's context.
func NewChat(m *Model, tok *bpe.QwenTokenizer) (*llm.ChatModel, error) {
	if !m.Config.Head {
		return nil, fmt.Errorf("qwen3: chatting needs a model with Config.Head")
	}
	return llm.NewChatModel(m, ChatFormat(tok)), nil
}

// NoThinkSampler is Qwen's recommended sampling without thinking, from its
// model card. generation_config.json has the recommendation for thinking.
var NoThinkSampler = llm.Sampler{Temperature: 0.7, TopK: 20, TopP: 0.8}

// ChatFormat is how Qwen3 writes chats.
func ChatFormat(tok *bpe.QwenTokenizer) llm.Format {
	token := func(name string) int {
		id, ok := bpe.QwenToken(name)
		if !ok {
			panic("qwen3: no token " + name)
		}
		return id
	}
	return llm.Format{
		Tokenizer:  tok,
		Render:     RenderChat,
		Stop:       []int{token("<|im_end|>"), bpe.QwenEndOfText},
		ThinkStart: token("<think>"),
		ThinkEnd:   token("</think>"),
	}
}

// RenderChat writes a chat as Qwen3's chat template does, with the start of
// the assistant's reply, without tools. If think is false, the reply starts
// with an empty thought, which keeps the model from thinking.
func RenderChat(msgs []llm.Message, think bool) (string, error) {
	var b strings.Builder
	// Reasoning is kept for the assistant's messages after the last query.
	lastQuery := len(msgs) - 1
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == llm.User {
			lastQuery = i
			break
		}
	}
	for i, msg := range msgs {
		switch msg.Role {
		case llm.System, llm.User:
			b.WriteString("<|im_start|>" + string(msg.Role) + "\n" + msg.Content + "<|im_end|>\n")
		case llm.Assistant:
			content, reasoning := msg.Content, msg.Thinking
			if before, _, ok := strings.Cut(content, "</think>"); ok && reasoning == "" {
				before = strings.TrimRight(before, "\n")
				if i := strings.LastIndex(before, "<think>"); i >= 0 {
					before = before[i+len("<think>"):]
				}
				reasoning = strings.TrimLeft(before, "\n")
				content = content[strings.LastIndex(content, "</think>")+len("</think>"):]
				content = strings.TrimLeft(content, "\n")
			}
			b.WriteString("<|im_start|>assistant\n")
			if i > lastQuery && (i == len(msgs)-1 || reasoning != "") {
				b.WriteString("<think>\n" + strings.Trim(reasoning, "\n") + "\n</think>\n\n" + strings.TrimLeft(content, "\n"))
			} else {
				b.WriteString(content)
			}
			b.WriteString("<|im_end|>\n")
		default:
			return "", fmt.Errorf("qwen3: unsupported role %q", msg.Role)
		}
	}
	b.WriteString("<|im_start|>assistant\n")
	if !think {
		b.WriteString("<think>\n\n</think>\n\n")
	}
	return b.String(), nil
}
