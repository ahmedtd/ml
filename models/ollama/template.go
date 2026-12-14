package ollama

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"text/template"
	"text/template/parse"
	"time"

	"github.com/ahmedtd/ml/models/llm"
)

// Template is a model's chat template, a Go text/template that Ollama runs
// over a chat's messages.
type Template struct {
	t *template.Template
	// system is the model's default system prompt.
	system string
}

// funcs are the functions Ollama gives templates.  Tools aren't supported,
// so toTypeScriptType is never called with one.
var funcs = template.FuncMap{
	"json": func(v any) string {
		b, _ := json.Marshal(v)
		return string(b)
	},
	"currentDate":      func(...string) string { return time.Now().Format("2006-01-02") },
	"yesterdayDate":    func(...string) string { return time.Now().AddDate(0, 0, -1).Format("2006-01-02") },
	"toTypeScriptType": func(any) string { return "any" },
}

// ChatTemplate parses the model's template.  Only templates over .Messages
// are supported, not Ollama's older ones over .Prompt and .Response.
func (m *Model) ChatTemplate() (*Template, error) {
	if m.Template == "" {
		return nil, fmt.Errorf("model %s has no template", m.Name)
	}
	t, err := template.New("").Option("missingkey=zero").Funcs(funcs).Parse(m.Template)
	if err != nil {
		return nil, fmt.Errorf("model %s's template: %w", m.Name, err)
	}
	if !vars(t)["messages"] {
		return nil, fmt.Errorf("model %s's template doesn't use .Messages; older templates aren't supported", m.Name)
	}
	return &Template{t: t, system: m.System}, nil
}

// vars returns the names of the fields a template refers to, lowercased, as
// Ollama's Template.Vars does.
func vars(t *template.Template) map[string]bool {
	found := map[string]bool{}
	var walk func(parse.Node)
	walk = func(n parse.Node) {
		switch n := n.(type) {
		case *parse.ListNode:
			if n != nil {
				for _, c := range n.Nodes {
					walk(c)
				}
			}
		case *parse.ActionNode:
			walk(n.Pipe)
		case *parse.PipeNode:
			if n != nil {
				for _, c := range n.Cmds {
					walk(c)
				}
			}
		case *parse.CommandNode:
			for _, a := range n.Args {
				walk(a)
			}
		case *parse.FieldNode:
			for _, id := range n.Ident {
				found[strings.ToLower(id)] = true
			}
		case *parse.VariableNode:
			for _, id := range n.Ident[1:] {
				found[strings.ToLower(id)] = true
			}
		case *parse.ChainNode:
			walk(n.Node)
			for _, id := range n.Field {
				found[strings.ToLower(id)] = true
			}
		case *parse.IfNode:
			walk(n.Pipe)
			walk(n.List)
			walk(n.ElseList)
		case *parse.RangeNode:
			walk(n.Pipe)
			walk(n.List)
			walk(n.ElseList)
		case *parse.WithNode:
			walk(n.Pipe)
			walk(n.List)
			walk(n.ElseList)
		case *parse.TemplateNode:
			walk(n.Pipe)
		}
	}
	for _, tt := range t.Templates() {
		if tt.Tree != nil {
			walk(tt.Tree.Root)
		}
	}
	return found
}

// PrefersGGUFTemplate says whether Ollama 0.40.16 would render chats with
// the chat template in the model's GGUF file (a Jinja template, which
// llama.cpp runs), chatTemplate, rather than the Go template of its
// Modelfile.  It does if $OLLAMA_GO_TEMPLATE is false, or if it's unset and
// the GGUF's template offers more (tools, say) than the Go template, by
// Ollama's heuristics.  Models with Ollama's own renderers aren't
// supported.
func (m *Model) PrefersGGUFTemplate(chatTemplate string) bool {
	if chatTemplate == "" {
		return false
	}
	if m.Template == "" {
		return true
	}
	if env, err := strconv.ParseBool(os.Getenv("OLLAMA_GO_TEMPLATE")); err == nil {
		return !env
	}
	t, err := template.New("").Option("missingkey=zero").Funcs(funcs).Parse(m.Template)
	if err != nil {
		return true
	}
	v := vars(t)

	// The capabilities of each template.
	var goCaps, ggufCaps []string
	if v["tools"] {
		goCaps = append(goCaps, "tools")
	}
	if v["suffix"] {
		goCaps = append(goCaps, "insert")
	}
	if v["thinking"] && v["messages"] {
		goCaps = append(goCaps, "thinking") // roughly, thinking.InferTags
	}
	ggufTools := strings.Contains(chatTemplate, "tools") || strings.Contains(chatTemplate, "tool_call")
	if ggufTools {
		ggufCaps = append(ggufCaps, "tools")
	}
	if strings.Contains(chatTemplate, "<think>") && strings.Contains(chatTemplate, "</think>") ||
		(strings.Contains(chatTemplate, "content.split('</think>')") || strings.Contains(chatTemplate, `content.split("</think>")`)) &&
			!strings.Contains(chatTemplate, "reasoning_content") && !strings.Contains(chatTemplate, "<SPECIAL_12>") {
		ggufCaps = append(ggufCaps, "thinking")
	}

	goRoundTrip := v["tools"] && v["toolcalls"] &&
		(strings.Contains(m.Template, `eq .Role "tool"`) || strings.Contains(m.Template, "tool_response") || strings.Contains(m.Template, "TOOL_RESULTS"))
	ggufRoundTrip := ggufTools &&
		(strings.Contains(chatTemplate, "tool_calls") || strings.Contains(chatTemplate, "assistant_tool_call")) &&
		containsAny(chatTemplate, "tool_response", "tool_results", "role'] == 'tool'", `role'] == "tool"`, `role"] == 'tool'`,
			`role"] == "tool"`, "message.role == 'tool'", `message.role == "tool"`, "ipython")

	if len(ggufCaps) > len(goCaps) {
		return !goRoundTrip || ggufRoundTrip
	}
	same := len(ggufCaps) == len(goCaps)
	for _, c := range ggufCaps {
		same = same && slices.Contains(goCaps, c)
	}
	if !same || !slices.Contains(ggufCaps, "tools") {
		return false
	}
	if strings.Contains(chatTemplate, "[CALL_ID]") && strings.Contains(chatTemplate, "tool_call.id") {
		return true
	}
	return ggufRoundTrip && !goRoundTrip
}

func containsAny(s string, subs ...string) bool {
	for _, sub := range subs {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}

// WithSystem returns a chat as Ollama's /api/chat gives it to a template:
// with the model's system prompt first, if the chat doesn't start with a
// system message of its own.
func (m *Model) WithSystem(msgs []llm.Message) []llm.Message {
	return withSystem(m.System, msgs)
}

func withSystem(system string, msgs []llm.Message) []llm.Message {
	if system != "" && (len(msgs) == 0 || msgs[0].Role != llm.System) {
		return append([]llm.Message{{Role: llm.System, Content: system}}, msgs...)
	}
	return msgs
}

// message is a message as templates see it, with Ollama's field names.
type message struct {
	Role       string
	Content    string
	Thinking   string
	Images     []any
	ToolCalls  []any
	ToolName   string
	ToolCallID string
}

// Render writes a chat as Ollama's /api/chat does: the model's system prompt
// goes first if the chat doesn't start with one of its own, consecutive
// messages of a role are joined with blank lines, and .System is all the
// system messages.  The template ends with the start of the reply.
func (t *Template) Render(msgs []llm.Message, think bool) (string, error) {
	msgs = withSystem(t.system, msgs)
	var system []string
	var collated []*message
	for _, m := range msgs {
		if m.Role == llm.System {
			system = append(system, m.Content)
		}
		if n := len(collated); n > 0 && collated[n-1].Role == string(m.Role) {
			collated[n-1].Content += "\n\n" + m.Content
			continue
		}
		collated = append(collated, &message{Role: string(m.Role), Content: m.Content, Thinking: m.Thinking})
	}
	var b strings.Builder
	err := t.t.Execute(&b, map[string]any{
		"System":     strings.Join(system, "\n\n"),
		"Messages":   collated,
		"Tools":      nil,
		"Response":   "",
		"Think":      think,
		"ThinkLevel": "",
		"IsThinkSet": true,
	})
	if err != nil {
		return "", err
	}
	return b.String(), nil
}
