package main

import (
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/charmbracelet/x/ansi"
)

func TestMessageCardView(t *testing.T) {
	cards := makeMessageCards([]llm.Message{
		{Role: llm.Assistant, Thinking: "Hmm.", Content: "Fetching.", ToolCalls: []llm.ToolCall{{Name: "get", Arguments: []byte(`{"url":"u"}`)}}},
		{Role: llm.Tool, ToolName: "get", Content: strings.Repeat("line\n", 20)},
	})
	got := ansi.Strip(cards[0].View(80))
	for _, want := range []string{"assistant> ", "Hmm.", "Fetching.", `→ get {"url":"u"}`} {
		if !strings.Contains(got, want) {
			t.Errorf("assistant card %q doesn't contain %q", got, want)
		}
	}
	got = ansi.Strip(cards[1].View(80))
	if !strings.HasPrefix(got, "tool[get]> line") || !strings.Contains(got, "(12 more lines)") || strings.Count(got, "line ") != maxToolLines {
		t.Errorf("tool card:\n%s", got)
	}
}
