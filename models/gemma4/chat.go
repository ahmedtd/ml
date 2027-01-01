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
	if v := m.Vision(); v != nil {
		format.ImageToken = v.ImageToken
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
	for _, name := range []string{"<eos>", "<turn|>", "<|tool_response>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"} {
		id, ok := tok.Token(name)
		if !ok {
			return llm.Format{}, fmt.Errorf("gemma4: the tokenizer has no %s", name)
		}
		ids[name] = id
	}
	return llm.Format{
		Tokenizer: tok,
		Render:    RenderChat,
		// As in the model's generation_config.json: after its tool
		// calls, the model starts their results, for the caller to write.
		Stop:        []int{ids["<eos>"], ids["<turn|>"], ids["<|tool_response>"]},
		ThinkStart:  ids["<|channel>"],
		ThinkEnd:    ids["<channel|>"],
		ThinkHeader: "thought\n",
		Tools: &llm.ToolFormat{
			Start: ids["<|tool_call>"],
			End:   ids["<tool_call|>"],
			Parse: func(text string, _ []llm.ToolSpec) (llm.ToolCall, error) { return ParseToolCall(text) },
		},
	}, nil
}

// RenderChat writes a chat as Gemma 4's chat template does, with the tools
// that the model may call, and the start of the model's reply.  If think is
// false, the reply starts with an empty thought, which keeps the model from
// thinking.  A user's images are written before their message, and a tool's
// after its result, each as <|image|>, in place of the image's tokens (see llm.Format.ImageToken).
//
// The results of an assistant's tool calls, the messages with Role
// llm.Tool that follow it, are written in its turn, which goes on after
// them.  A result is matched to its call by ID, or else by ToolName.
func RenderChat(msgs []llm.Message, tools []llm.ToolSpec, think bool) (string, error) {
	var b strings.Builder
	b.WriteString("<bos>")
	// prevType is what was written last, as the template tracks it.
	prevType := ""
	system := len(msgs) > 0 && msgs[0].Role == llm.System
	if think || len(tools) > 0 || system {
		b.WriteString("<|turn>system\n")
		if think {
			b.WriteString("<|think|>\n")
			prevType = "think"
		}
		if system {
			b.WriteString(strings.TrimSpace(msgs[0].Content))
			msgs = msgs[1:]
		}
		for _, t := range tools {
			if err := writeDeclaration(&b, t); err != nil {
				return "", err
			}
			prevType = "tool"
		}
		b.WriteString("<turn|>\n")
	}

	lastUser := -1
	for i, msg := range msgs {
		if msg.Role == llm.User {
			lastUser = i
		}
	}
	var prevRole llm.Role // of the last message that isn't a tool's result
	for i, msg := range msgs {
		if msg.Role == llm.Tool {
			continue // written with the calls
		}
		prevType = ""
		var role string
		switch msg.Role {
		case llm.System, llm.User:
			role = string(msg.Role)
		case llm.Assistant:
			role = "model"
		default:
			return "", fmt.Errorf("gemma4: unsupported role %q", msg.Role)
		}
		// Messages from the assistant in a row, but for tools' results,
		// are one turn.
		if !(msg.Role == llm.Assistant && prevRole == llm.Assistant) {
			b.WriteString("<|turn>" + role + "\n")
		}
		if msg.Thinking != "" && i > lastUser {
			b.WriteString("<|channel>thought\n" + msg.Thinking + "\n<channel|>")
		}
		for _, tc := range msg.ToolCalls {
			if err := writeToolCall(&b, tc); err != nil {
				return "", err
			}
			prevType = "tool_call"
		}
		responded := false
		if len(msg.ToolCalls) > 0 {
			for _, result := range msgs[i+1:] {
				if result.Role != llm.Tool {
					break
				}
				name := result.ToolName
				if name == "" {
					name = "unknown"
				}
				for _, tc := range msg.ToolCalls {
					if tc.ID == result.ToolCallID {
						name = tc.Name
					}
				}
				writeToolResponse(&b, name, result.Content)
				for range result.Images {
					b.WriteString("<|image|>")
				}
				responded = true
				prevType = "tool_response"
			}
		}

		if len(msg.Images) > 0 && msg.Role != llm.User {
			return "", fmt.Errorf("gemma4: images are only supported in messages from the user and tools")
		}
		for range msg.Images {
			b.WriteString("<|image|>")
		}
		var content string
		if msg.Role == llm.Assistant {
			content = stripThinking(msg.Content)
		} else {
			content = strings.TrimSpace(msg.Content)
		}
		b.WriteString(content)

		var nextRole llm.Role // of the next message that isn't a tool's result
		for _, next := range msgs[i+1:] {
			if next.Role != llm.Tool {
				nextRole = next.Role
				break
			}
		}
		continues := msg.Role == llm.Assistant && nextRole == llm.Assistant && (len(msg.ToolCalls) == 0 || responded)
		switch {
		case prevType == "tool_call" && !responded:
			// The calls' results are to follow.
			b.WriteString("<|tool_response>")
		case continues:
		case responded && content == "" && nextRole == "":
			// The model goes on after the results.
		default:
			b.WriteString("<turn|>\n")
		}
		prevRole = msg.Role
	}

	switch prevType {
	case "tool_response":
		// The model goes on in its turn.
		if think {
			b.WriteString("<|channel>thought\n")
		}
	case "tool_call":
	default:
		b.WriteString("<|turn>model\n")
		if !think {
			b.WriteString("<|channel>thought\n<channel|>")
		}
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
