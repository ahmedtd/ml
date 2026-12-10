package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

// TestChatTemplate checks the chat's text, built a turn at a time as reply
// builds it, against HF's rendering of Gemma's chat template, from
// python/gen_gemma4_golden.py tokens.
func TestChatTemplate(t *testing.T) {
	data, err := os.ReadFile("../../bpe/testdata/gemma_tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Chats []struct {
			Messages []struct{ Role, Content string }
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
		var system string
		msgs := c.Messages
		if msgs[0].Role == "system" {
			system, msgs = msgs[0].Content, msgs[1:]
		}
		var chat strings.Builder
		for i, m := range msgs {
			switch m.Role {
			case "user":
				text, answer := turnText(chat.Len() == 0, system, c.Think, m.Content)
				if i == len(msgs)-1 {
					chat.WriteString(text)
				} else {
					chat.WriteString(text[:answer])
				}
			case "assistant":
				chat.WriteString(stripThinking(m.Content) + "<turn|>\n")
			}
		}
		if chat.String() != c.Text {
			t.Errorf("chat %+v:\n got %q\nwant %q", c.Messages, chat.String(), c.Text)
		}
	}
}
