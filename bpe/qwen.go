package bpe

import (
	_ "embed"
	"fmt"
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

// QwenTokenizer is the byte-level BPE tokenizer of Qwen2.5 and Qwen3. It
// matches the HF tokenizers implementation, which is what ComfyUI uses:
//
//  1. Split out the added tokens, such as <|im_start|>.
//  2. Normalize the rest to NFC.
//  3. Split it into words, digits, punctuation and whitespace. A word or
//     punctuation takes the space before it.
//  4. Apply byte-level BPE to each piece.
//
// It's safe for concurrent use.
type QwenTokenizer struct {
	bpe   *byteLevel
	added map[string]int
}

var newQwenTokenizer = sync.OnceValues(func() (*QwenTokenizer, error) {
	b, err := newByteLevel(qwenVocabJSON, qwenMergesTxt, "")
	if err != nil {
		return nil, fmt.Errorf("Qwen tokenizer: %w", err)
	}
	if len(b.vocab) != QwenEndOfText {
		return nil, fmt.Errorf("Qwen tokenizer: the vocab has %d tokens, want %d", len(b.vocab), QwenEndOfText)
	}
	t := &QwenTokenizer{bpe: b, added: map[string]int{}}
	for i, tok := range qwenAdded {
		t.added[tok] = QwenEndOfText + i
	}
	return t, nil
})

// NewQwenTokenizer returns the Qwen tokenizer, built from the embedded vocab
// and merges. The tokenizer is built once and shared.
func NewQwenTokenizer() (*QwenTokenizer, error) { return newQwenTokenizer() }

// Encode tokenizes text. It adds no start or end tokens, since Qwen has none.
func (t *QwenTokenizer) Encode(text string) []int {
	// tokenizers works on valid Unicode.
	text = strings.ToValidUTF8(text, "�")
	var ids []int
	for text != "" {
		chunk, rest, special := SpecialTokensChunker(text, qwenAdded)
		text = rest
		if special {
			ids = append(ids, t.added[chunk])
			continue
		}
		for chunk = norm.NFC.String(chunk); chunk != ""; {
			n := qwenSplit(chunk)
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
		case 0 <= id && id < QwenEndOfText:
			out = append(out, t.bpe.decode(id)...)
		case QwenEndOfText <= id && id < QwenEndOfText+len(qwenAdded):
			out = append(out, qwenAdded[id-QwenEndOfText]...)
		}
	}
	return out
}

// QwenToken returns the id of an added token, such as "<|im_end|>".
func QwenToken(name string) (int, bool) {
	i := slices.Index(qwenAdded, name)
	if i < 0 {
		return 0, false
	}
	return QwenEndOfText + i, true
}

// qwenSplit returns the length of the first piece of s, which must not be
// empty.
func qwenSplit(s string) int {
	m := qwenPretokenize.FindStringSubmatchIndex(s)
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
