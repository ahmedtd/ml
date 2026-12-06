package bpe

import (
	"bufio"
	"bytes"
	_ "embed"
	"encoding/json"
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
	vocab map[string]int
	inv   map[int]string
	ranks map[[2]string]int
	// byteRunes[b] is the GPT-2 alphabet symbol for byte b, and runeBytes
	// is its inverse.
	byteRunes [256]string
	runeBytes map[rune]byte

	mu    sync.Mutex
	cache map[string][]int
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
	t := &CLIPTokenizer{
		ranks: map[[2]string]int{},
		cache: map[string][]int{},
	}
	if err := json.Unmarshal(vocabJSON, &t.vocab); err != nil {
		return nil, fmt.Errorf("parsing CLIP vocab: %w", err)
	}

	s := bufio.NewScanner(bytes.NewReader(mergesTxt))
	for line := 0; s.Scan(); line++ {
		if line == 0 && strings.HasPrefix(s.Text(), "#version") {
			continue
		}
		a, b, ok := strings.Cut(s.Text(), " ")
		if !ok {
			if s.Text() == "" {
				continue
			}
			return nil, fmt.Errorf("CLIP merges line %d: %q is not a pair", line+1, s.Text())
		}
		pair := [2]string{a, b}
		if _, dup := t.ranks[pair]; !dup {
			t.ranks[pair] = len(t.ranks)
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}

	t.inv = make(map[int]string, len(t.vocab))
	for sym, id := range t.vocab {
		t.inv[id] = sym
	}
	t.runeBytes = map[rune]byte{}
	for b, r := range gpt2ByteRunes() {
		t.byteRunes[b] = string(r)
		t.runeBytes[r] = byte(b)
	}

	// Every byte, alone and at the end of a word, must be in the vocab, or
	// some inputs can't be tokenized.
	for _, r := range t.byteRunes {
		for _, sym := range []string{r, r + clipEndOfWord} {
			if _, ok := t.vocab[sym]; !ok {
				return nil, fmt.Errorf("CLIP vocab is missing byte symbol %q", sym)
			}
		}
	}
	return t, nil
}

// gpt2ByteRunes is GPT-2's bytes_to_unicode: printable Latin-1 bytes stand
// for themselves, and the rest map, in order, to code points from 256 up.
// This keeps whitespace and control bytes out of the BPE symbols.
func gpt2ByteRunes() [256]rune {
	var out [256]rune
	n := 0
	for b := range 256 {
		if ('!' <= b && b <= '~') || ('¡' <= b && b <= '¬') || ('®' <= b && b <= 'ÿ') {
			out[b] = rune(b)
		} else {
			out[b] = rune(256 + n)
			n++
		}
	}
	return out
}

// Encode tokenizes text, without the start and end tokens.
func (t *CLIPTokenizer) Encode(text string) []int {
	var ids []int
	for text != "" {
		chunk, rest, special := SpecialTokensChunker(text, []string{"<|startoftext|>", "<|endoftext|>"})
		text = rest
		if special {
			ids = append(ids, t.vocab[chunk])
			continue
		}
		for _, piece := range clipPretokenize.FindAllString(clipNormalize(chunk), -1) {
			ids = append(ids, t.bpe(piece)...)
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

// bpe tokenizes one pre-tokenized piece.
func (t *CLIPTokenizer) bpe(piece string) []int {
	t.mu.Lock()
	ids, ok := t.cache[piece]
	t.mu.Unlock()
	if ok {
		return ids
	}

	// One symbol per byte, in the GPT-2 alphabet, with the end-of-word
	// marker on the last.
	syms := make([]string, 0, len(piece))
	for i := 0; i < len(piece); i++ {
		syms = append(syms, t.byteRunes[piece[i]])
	}
	syms[len(syms)-1] += clipEndOfWord

	// Repeatedly merge the adjacent pair with the lowest rank (leftmost on
	// ties). Pieces are short, so the quadratic scan is fine.
	for len(syms) > 1 {
		best, bestRank := -1, len(t.ranks)
		for i := 0; i+1 < len(syms); i++ {
			if r, ok := t.ranks[[2]string{syms[i], syms[i+1]}]; ok && r < bestRank {
				best, bestRank = i, r
			}
		}
		if best < 0 {
			break
		}
		syms[best] += syms[best+1]
		syms = append(syms[:best+1], syms[best+2:]...)
	}

	ids = make([]int, len(syms))
	for i, s := range syms {
		id, ok := t.vocab[s]
		if !ok {
			id = CLIPEndOfText // the unknown token
		}
		ids[i] = id
	}

	t.mu.Lock()
	if len(t.cache) < 1<<16 {
		t.cache[piece] = ids
	}
	t.mu.Unlock()
	return ids
}
