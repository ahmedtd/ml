package bpe

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
)

// clip_tokens.json is written by python/gen_text_encoder_golden.py from the HF
// CLIPTokenizer that ComfyUI uses. Its ids include the start and end tokens.
func TestCLIPTokenizerMatchesHF(t *testing.T) {
	data, err := os.ReadFile("testdata/clip_tokens.json")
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
	tok, err := NewCLIPTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	if len(cases) < 10 {
		t.Fatalf("only %d cases in testdata/clip_tokens.json", len(cases))
	}
	for _, c := range cases {
		got := append([]int{CLIPStartOfText}, tok.Encode(c.Text)...)
		got = append(got, CLIPEndOfText)
		if !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
}

func TestCLIPEncodeContext(t *testing.T) {
	tok, err := NewCLIPTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	// ComfyUI's input for "a photo of a cat" (see the clip golden file).
	got := tok.EncodeContext("a photo of a cat")
	want := []int{CLIPStartOfText, 320, 1125, 539, 320, 2368, CLIPEndOfText}
	for len(want) < CLIPContextLength {
		want = append(want, CLIPEndOfText)
	}
	if !slices.Equal(got, want) {
		t.Errorf("EncodeContext = %v, want %v", got, want)
	}

	long := tok.EncodeContext(strings.Repeat("cat ", 80))
	if len(long) != CLIPContextLength || long[0] != CLIPStartOfText || long[76] != CLIPEndOfText || long[75] != 2368 {
		t.Errorf("EncodeContext(long) = %v; want start, 75 cats, end", long)
	}
}

func TestCLIPDecode(t *testing.T) {
	tok, err := NewCLIPTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	if got, want := tok.Decode(tok.Encode("A Photo, of a CAT!  it's 4K")), "a photo , of a cat ! it 's 4 k"; got != want {
		t.Errorf("Decode = %q, want %q", got, want)
	}
}

func BenchmarkCLIPEncode(b *testing.B) {
	tok, err := NewCLIPTokenizer()
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		tok.Encode("A cyberpunk city at night, neon lights reflecting on rain-soaked streets, highly detailed")
	}
}
