package qwen4

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"os"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
)

// TestRenderChat checks RenderChat against Qwen4's encoder,
// encoding_qwen4.py, from python/gen_qwen4_golden.py chat.
func TestRenderChat(t *testing.T) {
	data, err := os.ReadFile("testdata/chat.json")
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
			Role      llm.Role `json:"role"`
			Content   string   `json:"content"`
			Reasoning string   `json:"reasoning_content"`
			ToolCalls []struct {
				Function function `json:"function"`
			} `json:"tool_calls"`
		} `json:"messages"`
		Tools []struct {
			Function function `json:"function"`
		} `json:"tools"`
		Think bool   `json:"think"`
		Text  string `json:"text"`
	}
	if err := json.Unmarshal(data, &chats); err != nil {
		t.Fatal(err)
	}
	if len(chats) < 8 {
		t.Fatalf("only %d chats", len(chats))
	}
	for i, c := range chats {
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
			t.Errorf("chat %d: %v", i, err)
			continue
		}
		if got != c.Text {
			t.Errorf("chat %d:\ngot  %q\nwant %q", i, got, c.Text)
		}
	}
}

func TestReorderToolResults(t *testing.T) {
	asst := llm.Message{Role: llm.Assistant, ToolCalls: []llm.ToolCall{{ID: "a", Name: "f"}, {ID: "b", Name: "g"}}}
	tool := func(id, content string) llm.Message {
		return llm.Message{Role: llm.Tool, ToolCallID: id, Content: content}
	}
	got, err := RenderChat([]llm.Message{asst, tool("b", "B"), tool("a", "A")}, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if i, j := strings.Index(got, "tool\nA"), strings.Index(got, "tool\nB"); i < 0 || j < i {
		t.Errorf("results by ID aren't in the calls' order:\n%s", got)
	}
	// One that doesn't name a call leaves the run as it is.
	got, err = RenderChat([]llm.Message{asst, tool("b", "B"), tool("", "A")}, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if i, j := strings.Index(got, "tool\nA"), strings.Index(got, "tool\nB"); i < 0 || j > i {
		t.Errorf("results without IDs were reordered:\n%s", got)
	}
}

func TestParseToolCall(t *testing.T) {
	tools := []llm.ToolSpec{{
		Name: "get_weather",
		Parameters: jsontext.Value(`{"type": "object", "properties": {
			"city": {"type": "string"}, "days": {"type": "integer"}, "on": {"type": ["boolean", "null"]},
			"unit": {"enum": ["C", "F"]}, "opts": {"properties": {}}}}`),
	}}
	for _, tc := range []struct{ text, name, args string }{
		{"\n<function=get_weather>\n<parameter=city>\nZürich\n</parameter>\n</function>\n", "get_weather", `{"city":"Zürich"}`},
		// The schema says how to read values: a string stays one.
		{"\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n<parameter=days>\n3.0\n</parameter>\n" +
			"<parameter=on>\ntrue\n</parameter>\n<parameter=unit>\nC\n</parameter>\n</function>\n",
			"get_weather", `{"city":"123","days":3,"on":true,"unit":"C"}`},
		// Values that aren't JSON of the schema's type are strings.
		{"\n<function=get_weather>\n<parameter=days>\nthree\n</parameter>\n<parameter=opts>\n[1]\n</parameter>\n</function>\n",
			"get_weather", `{"days":"three","opts":"[1]"}`},
		// Without a schema, JSON is read as JSON.
		{"\r\n<function=search>\r\n<parameter=q>\nline one\nline two\n</parameter>\n<parameter=n>\n5\n</parameter>\n" +
			"<parameter=o>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n", "search", `{"q":"line one\nline two","n":5,"o":{"a":[1,2]}}`},
		{"\n<function=now>\n</function>\n", "now", `{}`},
	} {
		got, err := ParseToolCall(tc.text, tools)
		if err != nil {
			t.Errorf("ParseToolCall(%q): %v", tc.text, err)
			continue
		}
		if got.Name != tc.name || string(got.Arguments) != tc.args {
			t.Errorf("ParseToolCall(%q) = %s %s, want %s %s", tc.text, got.Name, got.Arguments, tc.name, tc.args)
		}
	}
	for _, text := range []string{"", `{"name": "f", "arguments": {}}`, "\n<function=>\n</function>\n", "\n<function=f>\n"} {
		if got, err := ParseToolCall(text, tools); err == nil {
			t.Errorf("ParseToolCall(%q) = %+v, want an error", text, got)
		}
	}
}

// TestToolCallRoundTrip checks that ParseToolCall reads what RenderChat
// writes.
func TestToolCallRoundTrip(t *testing.T) {
	call := llm.ToolCall{Name: "f", Arguments: jsontext.Value(`{"s":"a\nb","n":3,"o":{"x":[1,true]}}`)}
	text, err := RenderChat([]llm.Message{{Role: llm.Assistant, ToolCalls: []llm.ToolCall{call}}}, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	_, body, _ := strings.Cut(text, "<tool_call>")
	body, _, _ = strings.Cut(body, "</tool_call>")
	got, err := ParseToolCall(body, nil)
	if err != nil {
		t.Fatal(err)
	}
	var a, b any
	if err := json.Unmarshal(got.Arguments, &a); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(call.Arguments, &b); err != nil {
		t.Fatal(err)
	}
	if got.Name != call.Name || !jsonEqual(a, b) {
		t.Errorf("ParseToolCall = %s %s, want %s %s", got.Name, got.Arguments, call.Name, call.Arguments)
	}
}

func jsonEqual(a, b any) bool {
	x, _ := json.Marshal(a, json.Deterministic(true))
	y, _ := json.Marshal(b, json.Deterministic(true))
	return string(x) == string(y)
}
