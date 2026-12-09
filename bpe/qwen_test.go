package bpe

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

// qwen_tokens.json is written by python/gen_zimage_golden.py from the HF
// tokenizer that ComfyUI uses.
func TestQwenTokenizerMatchesHF(t *testing.T) {
	data, err := os.ReadFile("testdata/qwen_tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text string
		IDs  []int
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	tok, err := NewQwenTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	if len(cases) < 10 {
		t.Fatalf("only %d cases in testdata/qwen_tokens.json", len(cases))
	}
	for _, c := range cases {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
}
