package zimage

import (
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
)

func TestEnhancedPrompt(t *testing.T) {
	for _, tc := range []struct{ reply, want string }{
		{"  A red fox in deep snow.\n", "A red fox in deep snow."},
		{"Here:\n```json\n{\"revised_prompt\": \"A red fox.\"}\n```\n", "A red fox."},
		// As the space does, a block that doesn't parse, or has no
		// revised_prompt, leaves the whole reply.
		{"```json\nnot json\n```", "```json\nnot json\n```"},
		{"```json\n{\"other\": 1}\n```", "```json\n{\"other\": 1}\n```"},
	} {
		if got := enhancedPrompt(tc.reply); got != tc.want {
			t.Errorf("enhancedPrompt(%q) = %q, want %q", tc.reply, got, tc.want)
		}
	}
}

func TestEnhancerMessages(t *testing.T) {
	msgs := EnhancerMessages("a red fox")
	if len(msgs) != 2 || msgs[0].Role != llm.System || msgs[1].Role != llm.User || msgs[1].Content != " " {
		t.Fatalf("EnhancerMessages = %+v, want a system message and a user message of one space", msgs)
	}
	if !strings.HasSuffix(msgs[0].Content, "User input prompt: a red fox") || strings.Contains(msgs[0].Content, "{prompt}") {
		t.Errorf("the system message doesn't end with the prompt: ...%q", msgs[0].Content[len(msgs[0].Content)-60:])
	}
}
