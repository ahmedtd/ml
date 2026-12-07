package comfy

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/sentencepiece"
)

// comfy_prompts.json is written by python/gen_text_encoder_golden.py tokens,
// by calling ComfyUI's own functions.
type goldenFile struct {
	Weights []struct {
		Text     string
		Segments [][2]any
	}
	Tokens []struct {
		Text string
		L    [][][2]any `json:"l"`
		T5   [][][2]any `json:"t5xxl"`
	}
}

func readGolden(t *testing.T) goldenFile {
	t.Helper()
	data, err := os.ReadFile("testdata/comfy_prompts.json")
	if err != nil {
		t.Fatal(err)
	}
	var g goldenFile
	if err := json.Unmarshal(data, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

func TestParseWeightsMatchesComfyUI(t *testing.T) {
	for _, c := range readGolden(t).Weights {
		got := ParseWeights(c.Text)
		if len(got) != len(c.Segments) {
			t.Errorf("ParseWeights(%q) = %v, ComfyUI gives %v", c.Text, got, c.Segments)
			continue
		}
		for i, s := range c.Segments {
			text, w := s[0].(string), weightOf(s[1])
			if got[i].Text != text || !sameFloat(got[i].Weight, w) {
				t.Errorf("ParseWeights(%q)[%d] = %+v, ComfyUI gives {%q %v}", c.Text, i, got[i], text, w)
			}
		}
	}
}

// weightOf decodes a number from the golden file, where the generator
// writes non-finite values as the strings "inf", "-inf", and "nan".
func weightOf(v any) float64 {
	switch v := v.(type) {
	case float64:
		return v
	case string:
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	}
	panic(fmt.Sprintf("bad number %v in golden file", v))
}

func sameFloat(a, b float64) bool {
	return a == b || (math.IsNaN(a) && math.IsNaN(b))
}

// CLIPConfig and T5Config as ComfyUI configures them for Flux.
func configs(t *testing.T) (clipCfg, t5Cfg TokenizerConfig) {
	ct, err := bpe.NewCLIPTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	tt, err := sentencepiece.NewT5Tokenizer()
	if err != nil {
		t.Fatal(err)
	}
	clipCfg = TokenizerConfig{
		Encode: ct.Encode, Start: bpe.CLIPStartOfText, End: bpe.CLIPEndOfText, Pad: bpe.CLIPEndOfText,
		MaxLength: bpe.CLIPContextLength, PadToMaxLength: true,
	}
	t5Cfg = TokenizerConfig{
		Encode: tt.Encode, Start: -1, End: sentencepiece.T5EndOfText, Pad: sentencepiece.T5Pad,
		MaxLength: 99999999, MinLength: sentencepiece.T5FluxLength,
	}
	return clipCfg, t5Cfg
}

func TestTokenizeMatchesComfyUI(t *testing.T) {
	clipCfg, t5Cfg := configs(t)
	for _, c := range readGolden(t).Tokens {
		for _, enc := range []struct {
			name string
			cfg  TokenizerConfig
			want [][][2]any
		}{{"clip_l", clipCfg, c.L}, {"t5xxl", t5Cfg, c.T5}} {
			got, err := Tokenize(c.Text, enc.cfg)
			if err != nil {
				t.Errorf("%s Tokenize(%q): %v", enc.name, c.Text, err)
				continue
			}
			if !sameChunks(got, enc.want) {
				t.Errorf("%s Tokenize(%q)\n got %v\nwant %v", enc.name, c.Text, got, enc.want)
			}
		}
	}
}

func sameChunks(got [][]Token, want [][][2]any) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range want {
		if len(got[i]) != len(want[i]) {
			return false
		}
		for j, tw := range want[i] {
			if got[i][j].ID != int(weightOf(tw[0])) || !sameFloat(got[i][j].Weight, weightOf(tw[1])) {
				return false
			}
		}
	}
	return true
}

func TestTokenizeRejectsEmbeddings(t *testing.T) {
	clipCfg, _ := configs(t)
	for _, p := range []string{"embedding:foo", "a embedding:foo", "a\nembedding:foo"} {
		if _, err := Tokenize(p, clipCfg); err == nil {
			t.Errorf("Tokenize(%q) succeeded", p)
		}
	}
}

func TestApplyWeights(t *testing.T) {
	z := []float32{1, 2, 3, 4, 5, 6}
	empty := []float32{1, 1, 1, 0, 0, 0}
	ApplyWeights(z, empty, []Token{{7, 1}, {8, 2}}, 3)
	want := []float32{1, 2, 3, 8, 10, 12}
	for i := range want {
		if z[i] != want[i] {
			t.Fatalf("ApplyWeights: z = %v, want %v", z, want)
		}
	}
}
