package qwen4

import (
	"encoding/json/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestTokenizer checks Qwen4's tokenizer against HF tokenizers' encoding of
// tokenizer-compat/tokenizer.json, from python/gen_qwen4_golden.py tokens.
func TestTokenizer(t *testing.T) {
	dir := realDir(t)
	if _, err := os.Stat(filepath.Join(dir, "tokenizer-compat")); err != nil {
		t.Skip(err)
	}
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join("testdata", "tokens.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text string `json:"text"`
		IDs  []int  `json:"ids"`
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) && !(len(got) == 0 && len(c.IDs) == 0) {
			t.Errorf("Encode(%q) = %v, want %v", c.Text, got, c.IDs)
		}
		if got := string(tok.Decode(c.IDs)); got != c.Text {
			t.Errorf("Decode(%v) = %q, want %q", c.IDs, got, c.Text)
		}
	}
}
