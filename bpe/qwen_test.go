package bpe

import (
	"encoding/json"
	"os"
	"slices"
	"testing"

	"golang.org/x/text/unicode/norm"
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

// Decoding undoes encoding, up to the NFC normalization, including when the
// tokens are decoded one at a time and a character is split between them.
func TestQwenDecode(t *testing.T) {
	tok, err := NewQwenTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{
		"", "hello, world", "café vs café", "日本語のテキスト 🎉👨‍👩‍👧",
		"<|im_start|>user\nhi<|im_end|>\n<think>\n\n</think>\n\n", "  \t\r\n x  ",
	} {
		ids := tok.Encode(text)
		want := norm.NFC.String(text)
		if got := string(tok.Decode(ids)); got != want {
			t.Errorf("Decode(Encode(%q)) = %q", text, got)
		}
		var joined []byte
		for _, id := range ids {
			joined = append(joined, tok.Decode([]int{id})...)
		}
		if string(joined) != want {
			t.Errorf("decoding %q a token at a time gives %q", text, joined)
		}
	}
	if got := tok.Decode([]int{151935, -1, 9707}); string(got) != "Hello" {
		t.Errorf("Decode of padding ids and Hello = %q", got)
	}
	if id, ok := QwenToken("<|im_end|>"); !ok || id != 151645 {
		t.Errorf(`QwenToken("<|im_end|>") = %d, %v`, id, ok)
	}
}
