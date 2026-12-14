package qwen3

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
)

// TestRenderChat checks RenderChat against HF's rendering of Qwen3's chat
// template, from python/gen_qwen3_golden.py template.
func TestRenderChat(t *testing.T) {
	data, err := os.ReadFile("testdata/chat_template.json")
	if err != nil {
		t.Fatal(err)
	}
	type function struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  jsontext.Value `json:"parameters"`
		Arguments   jsontext.Value `json:"arguments"`
	}
	var chats []struct {
		Messages []struct {
			Role      llm.Role
			Content   string
			Reasoning string `json:"reasoning_content"`
			ToolCalls []struct {
				Function function `json:"function"`
			} `json:"tool_calls"`
		}
		Tools []struct {
			Function function `json:"function"`
		}
		Think bool `json:"enable_thinking"`
		Text  string
	}
	if err := json.Unmarshal(data, &chats, json.MatchCaseInsensitiveNames(true)); err != nil {
		t.Fatal(err)
	}
	if len(chats) < 9 {
		t.Fatalf("only %d chats", len(chats))
	}
	for _, c := range chats {
		var msgs []llm.Message
		for _, m := range c.Messages {
			msg := llm.Message{Role: m.Role, Content: m.Content, Thinking: m.Reasoning}
			for _, tc := range m.ToolCalls {
				msg.ToolCalls = append(msg.ToolCalls, llm.ToolCall{Name: tc.Function.Name, Arguments: tc.Function.Arguments})
			}
			msgs = append(msgs, msg)
		}
		var tools []llm.ToolSpec
		for _, tool := range c.Tools {
			f := tool.Function
			tools = append(tools, llm.ToolSpec{Name: f.Name, Description: f.Description, Parameters: f.Parameters})
		}
		got, err := RenderChat(msgs, tools, c.Think)
		if err != nil {
			t.Fatal(err)
		}
		if got != c.Text {
			t.Errorf("chat %+v:\n got %q\nwant %q", c.Messages, got, c.Text)
		}
	}
}

func TestParseToolCall(t *testing.T) {
	for _, tc := range []struct {
		text string
		want llm.ToolCall
	}{
		{"\n{\"name\": \"get\", \"arguments\": {\"city\": \"Zürich\"}}\n", llm.ToolCall{Name: "get", Arguments: jsontext.Value(`{"city": "Zürich"}`)}},
		{`{"name": "get"}`, llm.ToolCall{Name: "get", Arguments: jsontext.Value(`{}`)}},
		{`{"name": "get", "arguments": null}`, llm.ToolCall{Name: "get", Arguments: jsontext.Value(`{}`)}},
		{`{"name": "get", "arguments": "{\"a\": 1}"}`, llm.ToolCall{Name: "get", Arguments: jsontext.Value(`{"a": 1}`)}},
	} {
		got, err := ParseToolCall(tc.text)
		if err != nil {
			t.Errorf("%q: %v", tc.text, err)
			continue
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%q: %+v (%s), want %+v (%s)", tc.text, got, got.Arguments, tc.want, tc.want.Arguments)
		}
	}
	for _, text := range []string{"", "get()", `{"arguments": {}}`, `{"name": "get", "arguments": "{"}`, `{"name": "get"} x`} {
		if got, err := ParseToolCall(text); err == nil {
			t.Errorf("%q: %+v, want an error", text, got)
		}
	}
}

// TestToolCallRoundTrip checks that a call that RenderChat writes is parsed
// back as it was.
func TestToolCallRoundTrip(t *testing.T) {
	call := llm.ToolCall{Name: "search", Arguments: jsontext.Value(`{"q": "say \"hi\"\n", "f": [1.5, null]}`)}
	var b strings.Builder
	if err := writeToolCall(&b, call); err != nil {
		t.Fatal(err)
	}
	text := strings.TrimSuffix(strings.TrimPrefix(b.String(), "<tool_call>"), "</tool_call>")
	got, err := ParseToolCall(text)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, call) {
		t.Errorf("%+v (%s), want %+v (%s)", got, got.Arguments, call, call.Arguments)
	}
}
