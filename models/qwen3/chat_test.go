package qwen3

import (
	"encoding/json"
	"os"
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
	var chats []struct {
		Messages []struct {
			Role      llm.Role
			Content   string
			Reasoning string `json:"reasoning_content"`
		}
		Think bool `json:"enable_thinking"`
		Text  string
	}
	if err := json.Unmarshal(data, &chats); err != nil {
		t.Fatal(err)
	}
	if len(chats) < 6 {
		t.Fatalf("only %d chats", len(chats))
	}
	for _, c := range chats {
		var msgs []llm.Message
		for _, m := range c.Messages {
			msgs = append(msgs, llm.Message{Role: m.Role, Content: m.Content, Thinking: m.Reasoning})
		}
		got, err := RenderChat(msgs, c.Think)
		if err != nil {
			t.Fatal(err)
		}
		if got != c.Text {
			t.Errorf("chat %+v:\n got %q\nwant %q", c.Messages, got, c.Text)
		}
	}
}
