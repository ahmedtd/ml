package gemma4

import (
	"encoding/json"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/toolbox/gguf"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// ggufFile opens a Gemma 4 12B GGUF file: $ML_GEMMA4_GGUF, or else unsloth's in
// the Hugging Face cache, quantized to Q4_K_S.  It skips the test if there's
// neither.
func ggufFile(t testing.TB) *gguf.File {
	f, err := gguf.Open(ggufPath(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	return f
}

func ggufPath(t testing.TB) string {
	path := os.Getenv("ML_GEMMA4_GGUF")
	if path == "" {
		var err error
		if path, err = hfhub.File("unsloth/gemma-4-12b-it-GGUF/gemma-4-12b-it-Q4_K_S.gguf"); err != nil {
			t.Skip("no Gemma 4 GGUF file: set ML_GEMMA4_GGUF")
		}
	}
	return path
}

func hfDir(t testing.TB) string {
	dir, err := DefaultDir()
	if err == nil {
		_, err = os.Stat(dir)
	}
	if err != nil {
		t.Skip("no google/gemma-4-12B-it: set ML_GEMMA4_DIR")
	}
	return dir
}

func TestGGUFConfig(t *testing.T) {
	f := ggufFile(t)
	want, err := LoadConfig(hfDir(t))
	if err != nil {
		t.Fatal(err)
	}
	got, err := ggufConfig(f)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("GGUF config\n %+v\nHF config\n %+v", got, want)
	}
}

// TestGGUFTokenizer checks the tokenizer of the GGUF file against HF's
// tokenization of the golden texts.
func TestGGUFTokenizer(t *testing.T) {
	f := ggufFile(t)
	tok, bos, err := TokenizerGGUF(f)
	if err != nil {
		t.Fatal(err)
	}
	if bos != "<bos>" {
		t.Errorf("bos %q", bos)
	}
	data, err := os.ReadFile("../../bpe/testdata/gemma_tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Tokens []struct {
			Text string
			IDs  []int
		}
		Chats []struct{ Text string }
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	// unsloth's files have <eos> as ordinary text (type 1), so it's only a
	// token by its ID.
	types, _ := f.KV["tokenizer.ggml.token_type"].([]int64)
	eosIsText := len(types) > 1 && types[1] == 1
	for _, c := range golden.Tokens {
		if eosIsText {
			c.Text = strings.ReplaceAll(c.Text, "<eos>", "")
			c.IDs = slices.DeleteFunc(c.IDs, func(id int) bool { return id == 1 })
		}
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
	for name, want := range map[string]int{"<eos>": 1, "<turn|>": 106, "<|turn>": 105, "<|channel>": 100, "<channel|>": 101} {
		if id, ok := tok.Token(name); !ok || id != want {
			t.Errorf("Token(%q) = %d, %v, want %d", name, id, ok, want)
		}
	}
	hf, err := bpe.LoadGemmaTokenizer(hfDir(t) + "/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range golden.Chats {
		if got, want := tok.Encode(c.Text), hf.Encode(c.Text); !slices.Equal(got, want) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, want)
		}
	}
}

// TestGGUFLayersNearHF runs the first layers of the GGUF model on the
// prompt of TestLayersMatchHF, and checks that its logits are near HF's for
// google/gemma-4-12B-it.  They can't match: the GGUF's weights are quantized
// to 4 to 6 bits.  But a misnamed or misread tensor would make them far apart.
func TestGGUFLayersNearHF(t *testing.T) {
	path := ggufPath(t)
	ref := goldendata.Open(t, "gemma4_layers.safetensors")
	tokens, _ := golden.Ints(t, ref, "tokens")
	want := rows(t, ref, "logits")
	acc := golden.Accelerators(t)["wgpu"]
	if acc == nil {
		t.Skip("no GPU")
	}
	m, err := LoadGGUF(acc, path, Options{Layers: 6, FP32: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := len(tokens) - len(want) + 1
	next := tokens[:prompt]
	for i, w := range want {
		got, err := m.Append(next)
		if err != nil {
			t.Fatal(err)
		}
		// Over the reference's sample of the logits: its largest, and
		// random others.
		var dot, gg, ww float64
		for k, wk := range w.V {
			g := got[w.Flat(k)]
			dot += float64(g) * float64(wk)
			gg += float64(g) * float64(g)
			ww += float64(wk) * float64(wk)
		}
		cos := dot / math.Sqrt(gg*ww)
		t.Logf("after %d tokens: cosine similarity %.5f", prompt+i, cos)
		if cos < 0.95 { // it's about 0.98 to 0.998; a misread tensor makes it 0.1 to 0.25
			t.Errorf("after %d tokens: cosine similarity %.5f to HF's logits", prompt+i, cos)
		}
		if i+1 < len(want) {
			next = tokens[prompt+i : prompt+i+1]
		}
	}
}
