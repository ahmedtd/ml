package bpe

import (
	_ "embed"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// The CLIP tokenizer files, copied from ComfyUI's comfy/sd1_tokenizer (which
// are those of openai/clip-vit-large-patch14).
var (
	//go:embed clip_vocab.json
	clipVocabJSON []byte

	//go:embed clip_merges.txt
	clipMergesTxt []byte
)

// Special token ids of the CLIP tokenizer.
const (
	CLIPStartOfText = 49406 // <|startoftext|>, BOS
	CLIPEndOfText   = 49407 // <|endoftext|>, EOS; also the pad and unknown token

	// CLIPContextLength is the number of positions in CLIP's text encoder.
	CLIPContextLength = 77
)

const clipEndOfWord = "</w>"

// clipPretokenize splits normalized text into pieces that BPE runs on
// separately. It's the Split pattern of the HF tokenizer, minus the special
// tokens (which CLIPTokenizer.Encode extracts first). Everything that doesn't
// match, which after normalization is just spaces, is dropped.
//
// Go's regexp, like Oniguruma, prefers the leftmost alternative, so "it's"
// becomes "it", "'s".
var clipPretokenize = regexp.MustCompile(`'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+`)

// CLIPTokenizer is the byte-level BPE tokenizer of OpenAI's CLIP text
// encoders. It matches the HF tokenizers implementation (CLIPTokenizer in
// transformers 5), which is what ComfyUI uses:
//
//  1. Split out the literal special tokens <|startoftext|> and <|endoftext|>.
//  2. Normalize: NFC, replace each run of whitespace with one space,
//     lowercase.
//  3. Split into words, numbers (one digit each), and punctuation runs.
//  4. Map each piece's UTF-8 bytes to GPT-2's printable byte alphabet, mark
//     the last symbol as the end of a word, and apply BPE merges by rank.
//
// It's safe for concurrent use.
type CLIPTokenizer struct {
	bpe       *byteLevel
	inv       map[int]string
	runeBytes map[rune]byte // the inverse of GPT-2's byte alphabet
}

var (
	clipOnce      sync.Once
	clipTokenizer *CLIPTokenizer
	clipErr       error
)

// NewCLIPTokenizer returns the CLIP tokenizer, built from the embedded vocab
// and merges. The tokenizer is built once and shared.
func NewCLIPTokenizer() (*CLIPTokenizer, error) {
	clipOnce.Do(func() {
		clipTokenizer, clipErr = newCLIPTokenizer(clipVocabJSON, clipMergesTxt)
	})
	return clipTokenizer, clipErr
}

func newCLIPTokenizer(vocabJSON, mergesTxt []byte) (*CLIPTokenizer, error) {
	b, err := newByteLevel(vocabJSON, mergesTxt, clipEndOfWord)
	if err != nil {
		return nil, fmt.Errorf("CLIP tokenizer: %w", err)
	}
	t := &CLIPTokenizer{bpe: b, inv: make(map[int]string, len(b.vocab)), runeBytes: map[rune]byte{}}
	for sym, id := range b.vocab {
		t.inv[id] = sym
	}
	for b, r := range gpt2ByteRunes() {
		t.runeBytes[r] = byte(b)
	}
	return t, nil
}

// Encode tokenizes text, without the start and end tokens.
func (t *CLIPTokenizer) Encode(text string) []int {
	var ids []int
	for text != "" {
		chunk, rest, special := SpecialTokensChunker(text, []string{"<|startoftext|>", "<|endoftext|>"})
		text = rest
		if special {
			ids = append(ids, t.bpe.vocab[chunk])
			continue
		}
		for _, piece := range clipPretokenize.FindAllString(clipNormalize(chunk), -1) {
			ids = append(ids, t.bpe.encode(piece)...)
		}
	}
	return ids
}

// EncodeContext tokenizes text the way ComfyUI does for Flux: start token,
// the text's tokens, end token, padded with end tokens to
// CLIPContextLength. Text that is too long is truncated, keeping the end
// token. (ComfyUI encodes overflow as further 77-token chunks, but Flux uses
// only the pooled output of the first chunk, so truncation gives the same
// result.)
func (t *CLIPTokenizer) EncodeContext(text string) []int {
	ids := make([]int, 0, CLIPContextLength)
	ids = append(ids, CLIPStartOfText)
	enc := t.Encode(text)
	if len(enc) > CLIPContextLength-2 {
		enc = enc[:CLIPContextLength-2]
	}
	ids = append(ids, enc...)
	for len(ids) < CLIPContextLength {
		ids = append(ids, CLIPEndOfText)
	}
	return ids
}

// Decode turns token ids back into text. It's lossy: case, whitespace, and
// normalization are gone, and words are separated by single spaces.
func (t *CLIPTokenizer) Decode(ids []int) string {
	var out []byte
	for _, id := range ids {
		for _, r := range strings.ReplaceAll(t.inv[id], clipEndOfWord, " ") {
			if r == ' ' {
				out = append(out, ' ')
			} else {
				out = append(out, t.runeBytes[r])
			}
		}
	}
	return strings.TrimSpace(string(out))
}

// clipNormalize applies the HF normalizer sequence NFC, Replace(\s+, " "),
// Lowercase.
func clipNormalize(s string) string {
	s = norm.NFC.String(s)
	var sb strings.Builder
	inSpace := false
	for _, r := range s {
		if unicode.IsSpace(r) {
			if !inSpace {
				sb.WriteByte(' ')
			}
			inSpace = true
			continue
		}
		inSpace = false
		// Rust's char::to_lowercase uses the full Unicode lowercase mapping;
		// Go's unicode.ToLower uses the simple one. They differ only for
		// U+0130 (İ), whose full mapping is two code points. (Final sigma
		// is context dependent, and tokenizers lowercases char by char, so
		// it gets σ like Go.)
		if r == 'İ' {
			sb.WriteString("i̇")
			continue
		}
		sb.WriteRune(unicode.ToLower(r))
	}
	return sb.String()
}
