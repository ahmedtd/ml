package qwen3

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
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
		Tools: &llm.ToolFormat{
			Start: token("<tool_call>"),
			End:   token("</tool_call>"),
			Parse: func(text string, _ []llm.ToolSpec) (llm.ToolCall, error) { return ParseToolCall(text) },
		},
	}
}

// ParseToolCall reads a tool call as Qwen3 writes it between <tool_call>
// and </tool_call>: a JSON object with the tool's name and its arguments.
func ParseToolCall(text string) (llm.ToolCall, error) {
	var call struct {
		Name      string         `json:"name"`
		Arguments jsontext.Value `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(text), &call); err != nil {
		return llm.ToolCall{}, fmt.Errorf("qwen3: tool call: %w", err)
	}
	if call.Name == "" {
		return llm.ToolCall{}, errors.New("qwen3: tool call without a name")
	}
	args := call.Arguments
	switch args.Kind() {
	case 'n', 0: // null, or none
		args = jsontext.Value("{}")
	case '"': // the arguments' JSON, in a string
		var s string
		if err := json.Unmarshal(args, &s); err != nil {
			return llm.ToolCall{}, fmt.Errorf("qwen3: tool call: %w", err)
		}
		args = jsontext.Value(s)
	}
	if !args.IsValid() {
		return llm.ToolCall{}, errors.New("qwen3: tool call's arguments aren't JSON")
	}
	return llm.ToolCall{Name: call.Name, Arguments: args}, nil
}

// toolJSON writes a tool's description as Qwen3's chat template does, from
// the form that Hugging Face's apply_chat_template takes.
func toolJSON(t llm.ToolSpec) (string, error) {
	type function struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  jsontext.Value `json:"parameters,omitzero"`
	}
	data, err := json.Marshal(struct {
		Type     string   `json:"type"`
		Function function `json:"function"`
	}{"function", function{t.Name, t.Description, t.Parameters}})
	if err != nil {
		return "", fmt.Errorf("qwen3: tool %s: %w", t.Name, err)
	}
	return llm.PythonJSON(data)
}

// writeToolCall writes a tool call as Qwen3 does, after <tool_call>.
func writeToolCall(b *strings.Builder, tc llm.ToolCall) error {
	args := "{}"
	if len(tc.Arguments) != 0 {
		var err error
		if args, err = llm.PythonJSON(tc.Arguments); err != nil {
			return fmt.Errorf("qwen3: arguments of call of %s: %w", tc.Name, err)
		}
	}
	b.WriteString("<tool_call>\n{\"name\": \"" + tc.Name + "\", \"arguments\": " + args + "}\n</tool_call>")
	return nil
}

// RenderChat writes a chat as Qwen3's chat template does, with the tools
// that the model may call, and the start of the assistant's reply. If think
// is false, the reply starts with an empty thought, which keeps the model
// from thinking.
func RenderChat(msgs []llm.Message, tools []llm.ToolSpec, think bool) (string, error) {
	var b strings.Builder
	system := len(msgs) > 0 && msgs[0].Role == llm.System
	if len(tools) > 0 {
		b.WriteString("<|im_start|>system\n")
		if system {
			b.WriteString(msgs[0].Content + "\n\n")
		}
		b.WriteString("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
			"You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
		for _, t := range tools {
			js, err := toolJSON(t)
			if err != nil {
				return "", err
			}
			b.WriteString("\n" + js)
		}
		b.WriteString("\n</tools>\n\nFor each function call, return a json object with function name and arguments " +
			"within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": " +
			"<args-json-object>}\n</tool_call><|im_end|>\n")
	} else if system {
		b.WriteString("<|im_start|>system\n" + msgs[0].Content + "<|im_end|>\n")
	}

	// Reasoning is kept for the assistant's messages after the last query:
	// the last message from the user that isn't tool results.
	lastQuery := len(msgs) - 1
	for i := len(msgs) - 1; i >= 0; i-- {
		c := msgs[i].Content
		if msgs[i].Role == llm.User && !(strings.HasPrefix(c, "<tool_response>") && strings.HasSuffix(c, "</tool_response>")) {
			lastQuery = i
			break
		}
	}
	for i, msg := range msgs {
		switch msg.Role {
		case llm.System, llm.User:
			if i == 0 && msg.Role == llm.System {
				continue // written above
			}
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
			for j, tc := range msg.ToolCalls {
				if j > 0 || content != "" {
					b.WriteString("\n")
				}
				if err := writeToolCall(&b, tc); err != nil {
					return "", err
				}
			}
			b.WriteString("<|im_end|>\n")
		case llm.Tool:
			// Tool results in a row are one turn from the user.
			if i == 0 || msgs[i-1].Role != llm.Tool {
				b.WriteString("<|im_start|>user")
			}
			b.WriteString("\n<tool_response>\n" + msg.Content + "\n</tool_response>")
			if i == len(msgs)-1 || msgs[i+1].Role != llm.Tool {
				b.WriteString("<|im_end|>\n")
			}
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
