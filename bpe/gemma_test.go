package bpe

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"
)

// gemmaTokenizer loads the tokenizer from $ML_GEMMA4_DIR, or the Hugging
// Face cache's google/gemma-4-12B-it, skipping the test if neither has it.
var gemmaTokenizer = sync.OnceValues(func() (*GemmaTokenizer, error) {
	dir := os.Getenv("ML_GEMMA4_DIR")
	if dir == "" {
		home, _ := os.UserHomeDir()
		m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/*"))
		if len(m) != 1 {
			return nil, os.ErrNotExist
		}
		dir = m[0]
	}
	return LoadGemmaTokenizer(filepath.Join(dir, "tokenizer.json"))
})

func loadGemma(t testing.TB) *GemmaTokenizer {
	tok, err := gemmaTokenizer()
	if os.IsNotExist(err) {
		t.Skip("no Gemma 4 tokenizer.json: set ML_GEMMA4_DIR")
	}
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// gemma_tokens.json is written by python/gen_gemma4_golden.py tokens.
func TestGemmaTokenizerMatchesHF(t *testing.T) {
	tok := loadGemma(t)
	data, err := os.ReadFile("testdata/gemma_tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Tokens []struct {
			Text string
			IDs  []int
		}
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden.Tokens) < 10 {
		t.Fatalf("only %d cases in testdata/gemma_tokens.json", len(golden.Tokens))
	}
	for _, c := range golden.Tokens {
		got := tok.Encode(c.Text)
		if !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
		// Decoding gives back the text, since nothing is normalized but
		// spaces, and every character is in the vocab or its bytes are.
		// A ▁ in the text decodes as a space, as in HF.
		if utf8.ValidString(c.Text) && !strings.Contains(c.Text, "▁") {
			if d := string(tok.Decode(got)); d != c.Text {
				t.Errorf("Decode(Encode(%q)) = %q", c.Text, d)
			}
		}
	}
}

func TestGemmaDecodeByToken(t *testing.T) {
	tok := loadGemma(t)
	text := "日本語 🦜 𓀀 <|turn>model\nx  y"
	var joined []byte
	for _, id := range tok.Encode(text) {
		joined = append(joined, tok.Decode([]int{id})...)
	}
	if string(joined) != text {
		t.Errorf("decoding %q a token at a time gives %q", text, joined)
	}
	if got := tok.Decode([]int{-1, 1 << 30, 9259}); string(got) != "Hello" {
		t.Errorf("Decode of invalid ids and Hello = %q", got)
	}
	for name, want := range map[string]int{"<turn|>": 106, "<|turn>": 105, "<bos>": GemmaBOS, "<eos>": GemmaEOS} {
		if id, ok := tok.Token(name); !ok || id != want {
			t.Errorf("Token(%q) = %d, %v, want %d", name, id, ok, want)
		}
	}
}

func BenchmarkGemmaEncode(b *testing.B) {
	tok := loadGemma(b)
	text := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 200)
	b.SetBytes(int64(len(text)))
	for b.Loop() {
		tok.Encode(text)
	}
}
