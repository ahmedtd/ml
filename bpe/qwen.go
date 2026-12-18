package bpe

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// The Qwen tokenizer files, copied from ComfyUI's
// comfy/text_encoders/qwen25_tokenizer. Qwen2.5 and Qwen3 share them.
var (
	//go:embed qwen_vocab.json
	qwenVocabJSON []byte

	//go:embed qwen_merges.txt
	qwenMergesTxt []byte
)

// QwenEndOfText is the id of <|endoftext|>, which Qwen uses for padding.
const QwenEndOfText = 151643

// qwenAdded are the tokens that aren't in the vocab file, with ids from
// QwenEndOfText up. They're recognized in text before anything else.
var qwenAdded = []string{
	"<|endoftext|>", "<|im_start|>", "<|im_end|>",
	"<|object_ref_start|>", "<|object_ref_end|>",
	"<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
	"<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
	"<tool_call>", "</tool_call>",
	"<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
	"<|repo_name|>", "<|file_sep|>",
	"<tool_response>", "</tool_response>", "<think>", "</think>",
}

// qwenPretokenize matches the next piece that BPE runs on. It's HF's Split
// pattern,
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// with \s spelled out, since Go's is only ASCII, and without the lookahead,
// which Go doesn't have. qwenSplit does that part: the last alternative is
// the capture group.
var qwenPretokenize = func() *regexp.Regexp {
	const space = `\t-\r\x{85}\p{Z}`
	return regexp.MustCompile(`^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^` + space + `\p{L}\p{N}]+[\r\n]*|[` + space + `]*[\r\n]+|([` + space + `]+))`)
}()

// qwen4Pretokenize is qwenPretokenize for Qwen4's pattern, qwen4SplitRegex,
// which keeps combining marks (\p{M}) with the letters before them.
var qwen4Pretokenize = func() *regexp.Regexp {
	const space = `\t-\r\x{85}\p{Z}`
	return regexp.MustCompile(`^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^` + space + `\p{L}\p{M}\p{N}]+[\r\n]*|[` + space + `]*[\r\n]+|([` + space + `]+))`)
}()

// QwenTokenizer is the byte-level BPE tokenizer of Qwen2.5 and Qwen3, or of
// another Qwen with a different vocab (see LoadQwenTokenizer). It matches the
// HF tokenizers implementation, which is what ComfyUI uses:
//
//  1. Split out the added tokens, such as <|im_start|>.
//  2. Normalize the rest to NFC (but not for Qwen4).
//  3. Split it into words, digits, punctuation and whitespace. A word or
//     punctuation takes the space before it.
//  4. Apply byte-level BPE to each piece (Qwen4's taking a piece that's in
//     the vocab as it is).
//
// It's safe for concurrent use.
type QwenTokenizer struct {
	bpe   *byteLevel
	added map[string]int
	// matched are the added tokens, longest first, so that one isn't
	// taken for another that it starts with.
	matched []string
	// names are the added tokens, by id - len(vocab).
	names []string
	// nfc says whether text is normalized to NFC; pretokenize splits it.
	nfc         bool
	pretokenize *regexp.Regexp
}

var newQwenTokenizer = sync.OnceValues(func() (*QwenTokenizer, error) {
	b, err := newByteLevel(qwenVocabJSON, qwenMergesTxt, "")
	if err != nil {
		return nil, fmt.Errorf("Qwen tokenizer: %w", err)
	}
	if len(b.vocab) != QwenEndOfText {
		return nil, fmt.Errorf("Qwen tokenizer: the vocab has %d tokens, want %d", len(b.vocab), QwenEndOfText)
	}
	return newQwen(b, qwenAdded), nil
})

// newQwen returns the tokenizer of a vocab and the tokens added after it, in
// order of their ids.
func newQwen(b *byteLevel, added []string) *QwenTokenizer {
	t := &QwenTokenizer{bpe: b, added: map[string]int{}, names: added, matched: slices.Clone(added), nfc: true, pretokenize: qwenPretokenize}
	for i, tok := range added {
		t.added[tok] = len(b.vocab) + i
	}
	slices.SortStableFunc(t.matched, func(a, b string) int { return len(b) - len(a) })
	return t
}

// LoadQwenTokenizer returns the tokenizer of a Qwen model's tokenizer.json,
// such as Qwen3.5's. Its vocab and merges may differ from Qwen3's, and its
// normalization and pre-tokenization may be Qwen4's.
func LoadQwenTokenizer(path string) (*QwenTokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var f struct {
		Normalizer   *struct{ Type string }
		PreTokenizer struct {
			Type          string
			Pretokenizers []struct {
				Type    string
				Pattern struct{ Regex string }
			}
		} `json:"pre_tokenizer"`
		Model struct {
			Type  string
			Vocab json.RawMessage
			// Merges are pairs, or strings "a b" in older files.
			Merges       []json.RawMessage
			IgnoreMerges bool `json:"ignore_merges"`
		}
		AddedTokens []struct {
			ID      int
			Content string
		} `json:"added_tokens"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	pre := f.PreTokenizer.Pretokenizers
	if f.Normalizer != nil && f.Normalizer.Type != "NFC" || f.PreTokenizer.Type != "Sequence" || len(pre) != 2 ||
		pre[0].Type != "Split" || pre[0].Pattern.Regex != qwenSplitRegex && pre[0].Pattern.Regex != qwen4SplitRegex ||
		pre[1].Type != "ByteLevel" || f.Model.Type != "BPE" {
		return nil, fmt.Errorf("%s: not a Qwen tokenizer: its normalization or pre-tokenization differ", path)
	}
	var merges strings.Builder
	for i, raw := range f.Model.Merges {
		var pair [2]string
		var s string
		if err := json.Unmarshal(raw, &pair); err == nil {
			fmt.Fprintf(&merges, "%s %s\n", pair[0], pair[1])
		} else if err := json.Unmarshal(raw, &s); err == nil {
			merges.WriteString(s + "\n")
		} else {
			return nil, fmt.Errorf("%s: merge %d is neither a pair nor a string", path, i)
		}
	}
	b, err := newByteLevel(f.Model.Vocab, []byte(merges.String()), "")
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	b.ignoreMerges = f.Model.IgnoreMerges
	var added []string
	for i, a := range f.AddedTokens {
		if a.ID != len(b.vocab)+i {
			return nil, fmt.Errorf("%s: added token %q has id %d, want %d: the added tokens must follow the vocab", path, a.Content, a.ID, len(b.vocab)+i)
		}
		added = append(added, a.Content)
	}
	t := newQwen(b, added)
	t.nfc = f.Normalizer != nil
	if pre[0].Pattern.Regex == qwen4SplitRegex {
		t.pretokenize = qwen4Pretokenize
	}
	return t, nil
}

// qwenSplitRegex is HF's Split pattern, which qwenPretokenize implements,
// and qwen4SplitRegex Qwen4's, which qwen4Pretokenize does.
const (
	qwenSplitRegex  = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	qwen4SplitRegex = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
)

// NewQwenTokenizer returns the Qwen tokenizer, built from the embedded vocab
// and merges. The tokenizer is built once and shared.
func NewQwenTokenizer() (*QwenTokenizer, error) { return newQwenTokenizer() }

// Encode tokenizes text. It adds no start or end tokens, since Qwen has none.
func (t *QwenTokenizer) Encode(text string) []int {
	// tokenizers works on valid Unicode.
	text = strings.ToValidUTF8(text, "�")
	var ids []int
	for text != "" {
		chunk, rest, special := SpecialTokensChunker(text, t.matched)
		text = rest
		if special {
			ids = append(ids, t.added[chunk])
			continue
		}
		if t.nfc {
			chunk = norm.NFC.String(chunk)
		}
		for chunk != "" {
			n := qwenSplit(t.pretokenize, chunk)
			ids = append(ids, t.bpe.encode(chunk[:n])...)
			chunk = chunk[n:]
		}
	}
	return ids
}

// Decode returns the text of tokens. It's the bytes the tokens stand for,
// which needn't be valid UTF-8: a character can be split between tokens.
// Added tokens, such as <|im_end|>, are written out; ids that are neither in
// the vocab nor added, such as the padding at the end of Qwen3's embeddings,
// are skipped.
func (t *QwenTokenizer) Decode(tokens []int) []byte {
	var out []byte
	for _, id := range tokens {
		switch {
		case 0 <= id && id < len(t.bpe.vocab):
			out = append(out, t.bpe.decode(id)...)
		case len(t.bpe.vocab) <= id && id < len(t.bpe.vocab)+len(t.names):
			out = append(out, t.names[id-len(t.bpe.vocab)]...)
		}
	}
	return out
}

// Token returns the id of an added token, such as "<|im_end|>".
func (t *QwenTokenizer) Token(name string) (int, bool) {
	id, ok := t.added[name]
	return id, ok
}

// QwenToken returns the id of an added token of Qwen3's, such as
// "<|im_end|>".
func QwenToken(name string) (int, bool) {
	i := slices.Index(qwenAdded, name)
	if i < 0 {
		return 0, false
	}
	return QwenEndOfText + i, true
}

// qwenSplit returns the length of the first piece of s, which must not be
// empty.
func qwenSplit(re *regexp.Regexp, s string) int {
	m := re.FindStringSubmatchIndex(s)
	if m == nil {
		// Every character is a letter, a number, whitespace, or none of them.
		panic(fmt.Sprintf("bpe: no Qwen piece at the start of %q", s))
	}
	n := m[1]
	if m[2] >= 0 && n < len(s) {
		// \s+(?!\S): whitespace followed by something else leaves its last
		// character for the next piece, unless that's all there is.
		if _, size := utf8.DecodeLastRuneInString(s[:n]); size < n {
			n -= size
		}
	}
	return n
}
