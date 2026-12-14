package gemma4

import (
	"encoding/json"
	"os"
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
	var golden struct {
		Chats []struct {
			Messages []llm.Message
			Think    bool `json:"enable_thinking"`
			Text     string
		}
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden.Chats) < 4 {
		t.Fatalf("only %d chats", len(golden.Chats))
	}
	for _, c := range golden.Chats {
		got, err := RenderChat(c.Messages, c.Think)
		if err != nil {
			t.Fatal(err)
		}
		if got != c.Text {
			t.Errorf("chat %+v:\n got %q\nwant %q", c.Messages, got, c.Text)
		}
	}
}
