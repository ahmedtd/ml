package sentencepiece

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

// t5_tokens.json is written by python/gen_text_encoder_golden.py from the HF
// T5TokenizerFast that ComfyUI uses. Its ids end with the end token.
func TestT5TokenizerMatchesHF(t *testing.T) {
	data, err := os.ReadFile("testdata/t5_tokens.json")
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
	if len(cases) < 10 {
		t.Fatalf("only %d cases in testdata/t5_tokens.json", len(cases))
	}
	tok, err := NewT5Tokenizer()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		got := append(tok.Encode(c.Text), T5EndOfText)
		if !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
}

func TestT5EncodeFlux(t *testing.T) {
	tok, err := NewT5Tokenizer()
	if err != nil {
		t.Fatal(err)
	}
	got := tok.EncodeFlux("a photo of a cat")
	want := []int{3, 9, 1202, 13, 3, 9, 1712, T5EndOfText}
	for len(want) < T5FluxLength {
		want = append(want, T5Pad)
	}
	if !slices.Equal(got, want) {
		t.Errorf("EncodeFlux = %v, want %v", got, want)
	}
}

func BenchmarkT5Encode(b *testing.B) {
	tok, err := NewT5Tokenizer()
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		tok.Encode("A cyberpunk city at night, neon lights reflecting on rain-soaked streets, highly detailed")
	}
}
