package gemma4

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
)

// TestRenderChat checks RenderChat against HF's rendering of Gemma's chat
// template, from python/gen_gemma4_golden.py tokens.
func TestRenderChat(t *testing.T) {
	data, err := os.ReadFile("../../bpe/testdata/gemma_tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	type function struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  jsontext.Value `json:"parameters"`
		Arguments   jsontext.Value `json:"arguments"`
	}
	var golden struct {
		Chats []struct {
			Messages []struct {
				Role       llm.Role `json:"role"`
				Content    string   `json:"content"`
				Reasoning  string   `json:"reasoning_content"`
				Name       string   `json:"name"`
				ToolCallID string   `json:"tool_call_id"`
				ToolCalls  []struct {
					ID       string   `json:"id"`
					Function function `json:"function"`
				} `json:"tool_calls"`
			} `json:"messages"`
			Tools []struct {
				Function function `json:"function"`
			} `json:"tools"`
			Think bool   `json:"enable_thinking"`
			Text  string `json:"text"`
		} `json:"chats"`
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden.Chats) < 9 {
		t.Fatalf("only %d chats", len(golden.Chats))
	}
	for _, c := range golden.Chats {
		var msgs []llm.Message
		for _, m := range c.Messages {
			msg := llm.Message{Role: m.Role, Content: m.Content, Thinking: m.Reasoning, ToolName: m.Name, ToolCallID: m.ToolCallID}
			for _, tc := range m.ToolCalls {
				msg.ToolCalls = append(msg.ToolCalls, llm.ToolCall{ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments})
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
		{`call:now{}`, llm.ToolCall{Name: "now", Arguments: jsontext.Value(`{}`)}},
		{
			`call:search{Filters:{a:null,b:true,C:[1.5,1e-05,-3]},n:3,q:<|"|>cats "and" {dogs}, [x]: y` + "\n" + `<|"|>}`,
			llm.ToolCall{Name: "search", Arguments: jsontext.Value(`{"Filters":{"a":null,"b":true,"C":[1.5,1e-05,-3]},"n":3,"q":"cats \"and\" {dogs}, [x]: y\n"}`)},
		},
		{` call:get { <|"|>k<|"|> : [ ] , m : { } } `, llm.ToolCall{Name: "get", Arguments: jsontext.Value(`{"k":[],"m":{}}`)}},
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
	for _, text := range []string{
		"", `now{}`, `call:{}`, `call:now`, `call:now{a:}`, `call:now{a:<|"|>x}`, `call:now{a:1,}x`,
		`call:now{a:True}`, `call:now{a:1}}`, `call:now{a:1,a:2}`, `call:now{a:[1 2]}`,
	} {
		if got, err := ParseToolCall(text); err == nil {
			t.Errorf("%q: %+v (%s), want an error", text, got, got.Arguments)
		}
	}
}

// TestToolCallRoundTrip checks that a call that RenderChat writes is parsed
// back as it was, but for the order of its keys.
func TestToolCallRoundTrip(t *testing.T) {
	call := llm.ToolCall{Name: "search", Arguments: jsontext.Value(`{"a":"say \"hi\"\n","b":[1.5,null,{"c":true}],"d":{}}`)}
	var b strings.Builder
	if err := writeToolCall(&b, call); err != nil {
		t.Fatal(err)
	}
	text := strings.TrimSuffix(strings.TrimPrefix(b.String(), "<|tool_call>"), "<tool_call|>")
	got, err := ParseToolCall(text)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, call) {
		t.Errorf("%+v (%s), want %+v (%s)", got, got.Arguments, call, call.Arguments)
	}
}

func TestPythonFloat(t *testing.T) {
	for f, want := range map[float64]string{
		0: "0.0", 1: "1.0", -0.25: "-0.25", 1.5: "1.5", 1e-05: "1e-05", 0.0001: "0.0001", 100000: "100000.0",
		1e15: "1000000000000000.0", 1e16: "1e+16", 1.2345e20: "1.2345e+20", 1.0 / 3: "0.3333333333333333", 1e-300: "1e-300",
	} {
		if got := pythonFloat(f); got != want {
			t.Errorf("pythonFloat(%v) = %s, want %s", f, got, want)
		}
	}
}
