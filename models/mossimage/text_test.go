package mossimage

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/bpe"
)

// prompt_tokens.json is from the release's tokenizer, run by transformers.
func TestTokensMatchTransformers(t *testing.T) {
	tok, err := bpe.LoadQwenTokenizer(TokenizerPath(releaseDir(t)))
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join("testdata", "prompt_tokens.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases struct {
		Texts []struct {
			Text string
			IDs  []int
		}
		Prompts []struct {
			Text, Formatted string
			IDs             []int
		}
	}
	if err := json.Unmarshal(data, &cases); err != nil || len(cases.Texts) < 10 || len(cases.Prompts) == 0 {
		t.Fatalf("%d texts and %d prompts, error %v", len(cases.Texts), len(cases.Prompts), err)
	}
	for _, c := range cases.Texts {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
	for _, c := range cases.Prompts {
		if got := FormatPrompt(c.Text); got != c.Formatted {
			t.Errorf("FormatPrompt(%q) = %q, want %q", c.Text, got, c.Formatted)
		}
		if got := promptTokens(tok, c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("promptTokens(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
}
