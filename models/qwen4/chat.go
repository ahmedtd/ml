package qwen4

import (
	"bytes"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/llm"
)

// LoadTokenizer loads Qwen4's tokenizer from a model's directory: its
// tokenizer-compat/tokenizer.json, which HF tokenizers reads.
func LoadTokenizer(dir string) (*bpe.QwenTokenizer, error) {
	return bpe.LoadQwenTokenizer(filepath.Join(dir, "tokenizer-compat", "tokenizer.json"))
}

// NewChat returns an llm.Chatter for Qwen4, which writes its chats as
// Qwen4's encoder (encoding_qwen4.py) does. It takes over m's context.
func NewChat(m *Model, tok *bpe.QwenTokenizer) (*llm.ChatModel, error) {
	f, err := ChatFormat(tok)
	if err != nil {
		return nil, err
	}
	return llm.NewChatModel(m, f), nil
}

// NoThinkSampler is Qwen4's recommended sampling without thinking, from its
// model card, but for its presence penalty of 1.5, which llm.Sampler doesn't
// have. generation_config.json has the recommendation for thinking.
var NoThinkSampler = llm.Sampler{Temperature: 0.7, TopK: 20, TopP: 0.8}

// ChatFormat is how Qwen4 writes chats, for its tokenizer.
func ChatFormat(tok *bpe.QwenTokenizer) (llm.Format, error) {
	ids := map[string]int{}
	for _, name := range []string{"<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"} {
		id, ok := tok.Token(name)
		if !ok {
			return llm.Format{}, fmt.Errorf("qwen4: the tokenizer has no %s", name)
		}
		ids[name] = id
	}
	return llm.Format{
		Tokenizer:  tok,
		Render:     RenderChat,
		Stop:       []int{ids["<|im_end|>"], ids["<|endoftext|>"]},
		ThinkStart: ids["<think>"],
		ThinkEnd:   ids["</think>"],
		Tools: &llm.ToolFormat{
			Start: ids["<tool_call>"],
			End:   ids["</tool_call>"],
			Parse: ParseToolCall,
		},
	}, nil
}

// RenderChat writes a chat as Qwen4's encoder does, with the tools that the
// model may call, and the start of the assistant's reply.
//
// The chat starts with a system message that sets the reasoning effort,
// high if think is true and off if not, followed by the tools. Unlike
// Qwen3's template, every assistant message keeps its reasoning. If think
// is false, the reply starts with an empty thought.
func RenderChat(msgs []llm.Message, tools []llm.ToolSpec, think bool) (string, error) {
	var b strings.Builder
	effort := "off"
	if think {
		effort = "high"
	}
	b.WriteString("<|im_start|>system\nReasoning effort is set to " + effort + ".")
	if len(tools) > 0 {
		b.WriteString("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
			"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
		for _, t := range tools {
			js, err := toolJSON(t)
			if err != nil {
				return "", err
			}
			b.WriteString(js + "\n")
		}
		b.WriteString("</tools>\n\nIf you choose to call a function, use exactly this format:\n" +
			"<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n" +
			"</parameter>\n</function>\n</tool_call>")
	}
	b.WriteString("<|im_end|>\n")

	for _, msg := range reorderToolResults(msgs) {
		switch msg.Role {
		case llm.System, llm.User:
			b.WriteString("<|im_start|>" + string(msg.Role) + "\n" + msg.Content + "<|im_end|>\n")
		case llm.Assistant:
			b.WriteString("<|im_start|>assistant\n<think>" + strings.TrimSpace(msg.Thinking) + "</think>" +
				strings.TrimSpace(msg.Content))
			for _, tc := range msg.ToolCalls {
				if err := writeToolCall(&b, tc); err != nil {
					return "", err
				}
			}
			b.WriteString("<|im_end|>\n")
		case llm.Tool:
			b.WriteString("<|im_start|>tool\n" + msg.Content + "\n<|im_end|>\n")
		default:
			return "", fmt.Errorf("qwen4: unsupported role %q", msg.Role)
		}
	}
	b.WriteString("<|im_start|>assistant\n<think>")
	if !think {
		b.WriteString("</think>")
	}
	return b.String(), nil
}

// reorderToolResults puts each run of tool results in the order of the
// calls of the assistant's message before them, if each names one of its
// calls by ToolCallID; otherwise it leaves the run as it is.
func reorderToolResults(msgs []llm.Message) []llm.Message {
	out := slices.Clone(msgs)
	var calls []llm.ToolCall
	for i := 0; i < len(out); {
		switch out[i].Role {
		case llm.Assistant:
			calls = out[i].ToolCalls
			i++
			continue
		case llm.Tool:
		default:
			i++
			continue
		}
		j := i
		for j < len(out) && out[j].Role == llm.Tool {
			j++
		}
		run := out[i:j]
		pos := make(map[string]int, len(run))
		ok := true
		for _, m := range run {
			k := slices.IndexFunc(calls, func(c llm.ToolCall) bool { return c.ID != "" && c.ID == m.ToolCallID })
			if k < 0 {
				ok = false
				break
			}
			// A call's first, if IDs repeat.
			pos[m.ToolCallID] = k
		}
		if ok {
			slices.SortStableFunc(run, func(a, b llm.Message) int { return pos[a.ToolCallID] - pos[b.ToolCallID] })
		}
		i = j
	}
	return out
}

// toolJSON writes a tool's description as Qwen4's encoder does.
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
		return "", fmt.Errorf("qwen4: tool %s: %w", t.Name, err)
	}
	return llm.PythonJSON(data)
}

// writeToolCall writes a tool call as Qwen4 does: each argument is a
// parameter, a string as it is and anything else as JSON.
func writeToolCall(b *strings.Builder, tc llm.ToolCall) error {
	b.WriteString("<tool_call>\n<function=" + tc.Name + ">\n")
	args := tc.Arguments
	if args.Kind() == '"' { // the arguments' JSON, in a string
		var s string
		if err := json.Unmarshal(args, &s); err != nil {
			return fmt.Errorf("qwen4: arguments of call of %s: %w", tc.Name, err)
		}
		args = jsontext.Value(strings.TrimSpace(s))
	}
	switch args.Kind() {
	case 0, 'n':
	case '{':
		dec := jsontext.NewDecoder(bytes.NewReader(args))
		if _, err := dec.ReadToken(); err != nil {
			return fmt.Errorf("qwen4: arguments of call of %s: %w", tc.Name, err)
		}
		for dec.PeekKind() != '}' {
			tok, err := dec.ReadToken()
			if err != nil {
				return fmt.Errorf("qwen4: arguments of call of %s: %w", tc.Name, err)
			}
			key := tok.String()
			v, err := dec.ReadValue()
			if err != nil {
				return fmt.Errorf("qwen4: arguments of call of %s: %w", tc.Name, err)
			}
			text := ""
			if v.Kind() == '"' {
				if err := json.Unmarshal(v, &text); err != nil {
					return fmt.Errorf("qwen4: arguments of call of %s: %w", tc.Name, err)
				}
			} else if text, err = llm.PythonJSON(v); err != nil {
				return fmt.Errorf("qwen4: arguments of call of %s: %w", tc.Name, err)
			}
			b.WriteString("<parameter=" + key + ">\n" + text + "\n</parameter>\n")
		}
	default:
		return fmt.Errorf("qwen4: arguments of call of %s aren't an object", tc.Name)
	}
	b.WriteString("</function>\n</tool_call>")
	return nil
}

var (
	toolCallRE  = regexp.MustCompile(`(?s)^\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n$`)
	parameterRE = regexp.MustCompile(`(?s)(?:^|\n)<parameter=(.*?)>\n(.*?)\n</parameter>`)
)

// ParseToolCall reads a tool call as Qwen4 writes it between <tool_call>
// and </tool_call>: the function, and each argument as a parameter. As
// Qwen4's SGLang parser (qwen4_detector.py) does, it reads a value as JSON
// unless the tool's schema says it's a string, and keeps the text as a
// string if it isn't JSON of the schema's type.
func ParseToolCall(text string, tools []llm.ToolSpec) (llm.ToolCall, error) {
	m := toolCallRE.FindStringSubmatch(text)
	if m == nil {
		return llm.ToolCall{}, errors.New("qwen4: tool call isn't <function=...>...</function>")
	}
	name := strings.TrimSpace(m[1])
	if name == "" {
		return llm.ToolCall{}, errors.New("qwen4: tool call without a name")
	}
	var schema struct {
		Properties map[string]any `json:"properties"`
	}
	for _, t := range tools {
		if t.Name == name && len(t.Parameters) > 0 {
			// A schema that isn't an object has no properties.
			_ = json.Unmarshal(t.Parameters, &schema)
			break
		}
	}
	var keys []string
	values := map[string]jsontext.Value{}
	for _, p := range parameterRE.FindAllStringSubmatch(strings.ReplaceAll(m[2], "\r\n", "\n"), -1) {
		key, raw := p[1], p[2]
		if _, ok := values[key]; !ok {
			keys = append(keys, key)
		}
		v, err := decodeValue(raw, schemaType(schema.Properties[key]))
		if err != nil {
			return llm.ToolCall{}, fmt.Errorf("qwen4: tool call's parameter %s: %w", key, err)
		}
		values[key] = v
	}
	var out bytes.Buffer
	enc := jsontext.NewEncoder(&out)
	if err := enc.WriteToken(jsontext.BeginObject); err != nil {
		return llm.ToolCall{}, err
	}
	for _, k := range keys {
		if err := enc.WriteToken(jsontext.String(k)); err != nil {
			return llm.ToolCall{}, err
		}
		if err := enc.WriteValue(values[k]); err != nil {
			return llm.ToolCall{}, err
		}
	}
	if err := enc.WriteToken(jsontext.EndObject); err != nil {
		return llm.ToolCall{}, err
	}
	return llm.ToolCall{Name: name, Arguments: jsontext.Value(bytes.TrimSpace(out.Bytes()))}, nil
}

// decodeValue reads a parameter's value, given its schema's type, as
// qwen4_detector.py's _decode_value does.
func decodeValue(raw, kind string) (jsontext.Value, error) {
	asString := func() (jsontext.Value, error) {
		q, err := jsontext.AppendQuote(nil, raw)
		return jsontext.Value(q), err
	}
	v := jsontext.Value(strings.TrimSpace(raw))
	if kind == "string" || !v.IsValid() {
		return asString()
	}
	var ok bool
	switch k := v.Kind(); kind {
	case "integer":
		if k != '0' {
			break
		}
		if !strings.ContainsAny(string(v), ".eE") {
			ok = true
			break
		}
		// A float that's an integer.
		f, err := strconv.ParseFloat(string(v), 64)
		if err == nil && f == float64(int64(f)) {
			return jsontext.Value(strconv.FormatInt(int64(f), 10)), nil
		}
	case "number":
		ok = k == '0'
	case "boolean":
		ok = k == 't' || k == 'f'
	case "object":
		ok = k == '{'
	case "array":
		ok = k == '['
	case "null":
		ok = k == 'n'
	default:
		ok = true
	}
	if !ok {
		return asString()
	}
	return v, nil
}

// schemaType infers the type of a JSON Schema, as qwen4_detector.py's
// _schema_type does, or returns "" if it can't.
func schemaType(schema any) string {
	s, ok := schema.(map[string]any)
	if !ok {
		return ""
	}
	switch t := s["type"].(type) {
	case string:
		return strings.ToLower(t)
	case []any:
		for _, item := range t {
			if item != "null" {
				return strings.ToLower(fmt.Sprint(item))
			}
		}
		return "null"
	}
	for _, union := range []string{"anyOf", "oneOf"} {
		if choices, ok := s[union].([]any); ok {
			for _, c := range choices {
				if t := schemaType(c); t != "" && t != "null" {
					return t
				}
			}
			return ""
		}
	}
	if _, ok := s["properties"]; ok {
		return "object"
	}
	if _, ok := s["items"]; ok {
		return "array"
	}
	enum, ok := s["enum"].([]any)
	if !ok {
		return ""
	}
	var values []any
	for _, v := range enum {
		if v != nil {
			values = append(values, v)
		}
	}
	all := func(f func(any) bool) bool { return !slices.ContainsFunc(values, func(v any) bool { return !f(v) }) }
	switch {
	case len(values) == 0:
		return "null"
	case all(func(v any) bool { _, ok := v.(string); return ok }):
		return "string"
	case all(func(v any) bool { _, ok := v.(bool); return ok }):
		return "boolean"
	case all(func(v any) bool { f, ok := v.(float64); return ok && f == float64(int64(f)) }):
		return "integer"
	case all(func(v any) bool { _, ok := v.(float64); return ok }):
		return "number"
	}
	return ""
}
