// Package sentencepiece implements SentencePiece Unigram tokenizers, as
// loaded from a HF tokenizers tokenizer.json, matching the behavior of the
// HF tokenizers library (the Rust "fast" tokenizers that transformers and
// ComfyUI use). It currently supports the pipeline that T5's tokenizer uses;
// see NewT5Tokenizer.
package sentencepiece

import (
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// The tokenizer of T5 v1.1 (and so of Flux's T5-XXL text encoder), copied
// from ComfyUI's comfy/text_encoders/t5_tokenizer.
//
//go:embed t5_tokenizer.json
var t5TokenizerJSON []byte

// Special token ids of the T5 tokenizer.
const (
	T5Pad        = 0 // <pad>
	T5EndOfText  = 1 // </s>
	T5Unknown    = 2 // <unk>
	T5FluxLength = 256
)

// metaspace is the symbol SentencePiece uses for a space.
const metaspace = "▁"

// unkPenalty is how much worse than the worst vocab piece an unknown
// character scores (tokenizers' K_UNK_PENALTY).
const unkPenalty = 10.0

// Tokenizer is a SentencePiece Unigram tokenizer with the normalization and
// pre-tokenization of an HF tokenizer.json:
//
//  1. Split out added (special) tokens, matched in the raw text.
//  2. Normalize each remaining segment: the SentencePiece precompiled
//     charsmap (NFKC-like, applied per grapheme cluster), strip trailing
//     whitespace, and replace each run of 2+ spaces with one "▁".
//  3. Metaspace: replace spaces with "▁", prepend "▁" unless the segment
//     already starts with one, and split before each "▁".
//  4. Segment each piece with the Viterbi algorithm, maximizing the sum of
//     the pieces' log probabilities. Characters no piece covers become the
//     unknown token, and runs of unknowns are fused into one.
//
// It's safe for concurrent use.
type Tokenizer struct {
	pieces   map[string]int
	scores   []float64
	maxPiece int // the longest piece, in bytes
	unkID    int
	unkScore float64

	added []string // in id order
	addID map[string]int

	charsmap *charsmap
}

// LoadHFJSON reads a tokenizer from an HF tokenizer.json. It accepts only
// the pipeline described on Tokenizer, and returns an error for any other.
func LoadHFJSON(data []byte) (*Tokenizer, error) {
	var j struct {
		AddedTokens []struct {
			ID         int    `json:"id"`
			Content    string `json:"content"`
			Normalized bool   `json:"normalized"`
			SingleWord bool   `json:"single_word"`
			LStrip     bool   `json:"lstrip"`
			RStrip     bool   `json:"rstrip"`
		} `json:"added_tokens"`
		Normalizer struct {
			Type        string `json:"type"`
			Normalizers []struct {
				Type                string `json:"type"`
				PrecompiledCharsmap string `json:"precompiled_charsmap"`
				StripLeft           bool   `json:"strip_left"`
				StripRight          bool   `json:"strip_right"`
				Pattern             struct {
					Regex string `json:"Regex"`
				} `json:"pattern"`
				Content string `json:"content"`
			} `json:"normalizers"`
		} `json:"normalizer"`
		PreTokenizer struct {
			Type          string `json:"type"`
			Replacement   string `json:"replacement"`
			PrependScheme string `json:"prepend_scheme"`
			Split         *bool  `json:"split"`
		} `json:"pre_tokenizer"`
		Model struct {
			Type         string               `json:"type"`
			UnkID        int                  `json:"unk_id"`
			Vocab        [][2]json.RawMessage `json:"vocab"`
			ByteFallback bool                 `json:"byte_fallback"`
		} `json:"model"`
	}
	if err := json.Unmarshal(data, &j); err != nil {
		return nil, fmt.Errorf("parsing tokenizer.json: %w", err)
	}

	// Check that the pipeline is the one we implement.
	n := j.Normalizer.Normalizers
	if j.Normalizer.Type != "Sequence" || len(n) != 3 ||
		n[0].Type != "Precompiled" ||
		n[1].Type != "Strip" || n[1].StripLeft || !n[1].StripRight ||
		n[2].Type != "Replace" || n[2].Pattern.Regex != " {2,}" || n[2].Content != metaspace {
		return nil, fmt.Errorf("unsupported normalizer in tokenizer.json")
	}
	p := j.PreTokenizer
	if p.Type != "Metaspace" || p.Replacement != metaspace || p.PrependScheme != "first" || (p.Split != nil && !*p.Split) {
		return nil, fmt.Errorf("unsupported pre_tokenizer %+v in tokenizer.json", p)
	}
	if j.Model.Type != "Unigram" || j.Model.ByteFallback {
		return nil, fmt.Errorf("unsupported model type %q (byte_fallback %v)", j.Model.Type, j.Model.ByteFallback)
	}

	t := &Tokenizer{
		pieces: map[string]int{},
		unkID:  j.Model.UnkID,
		addID:  map[string]int{},
	}
	minScore := math.Inf(1)
	for id, e := range j.Model.Vocab {
		var piece string
		var score float64
		if err := json.Unmarshal(e[0], &piece); err != nil {
			return nil, fmt.Errorf("vocab entry %d: %w", id, err)
		}
		if err := json.Unmarshal(e[1], &score); err != nil {
			return nil, fmt.Errorf("vocab entry %d: %w", id, err)
		}
		if _, dup := t.pieces[piece]; !dup {
			t.pieces[piece] = id
		}
		t.scores = append(t.scores, score)
		t.maxPiece = max(t.maxPiece, len(piece))
		minScore = min(minScore, score)
	}
	if t.unkID < 0 || t.unkID >= len(t.scores) {
		return nil, fmt.Errorf("unk_id %d out of range", t.unkID)
	}
	t.unkScore = minScore - unkPenalty

	for _, a := range j.AddedTokens {
		if a.Normalized || a.SingleWord || a.LStrip || a.RStrip {
			return nil, fmt.Errorf("unsupported options on added token %q", a.Content)
		}
		t.added = append(t.added, a.Content)
		t.addID[a.Content] = a.ID
	}

	cm, err := base64.StdEncoding.DecodeString(n[0].PrecompiledCharsmap)
	if err != nil {
		return nil, fmt.Errorf("decoding precompiled_charsmap: %w", err)
	}
	if t.charsmap, err = parseCharsmap(cm); err != nil {
		return nil, err
	}
	return t, nil
}

var (
	t5Once      sync.Once
	t5Tokenizer *Tokenizer
	t5Err       error
)

// NewT5Tokenizer returns T5's tokenizer, built once from the embedded
// tokenizer.json and shared.
func NewT5Tokenizer() (*Tokenizer, error) {
	t5Once.Do(func() { t5Tokenizer, t5Err = LoadHFJSON(t5TokenizerJSON) })
	return t5Tokenizer, t5Err
}

// Encode tokenizes text, without adding an end token.
func (t *Tokenizer) Encode(text string) []int {
	var ids []int
	for text != "" {
		seg, special, rest := t.nextSegment(text)
		text = rest
		if special {
			ids = append(ids, t.addID[seg])
			continue
		}
		for _, piece := range t.pretokenize(t.normalize(seg)) {
			ids = append(ids, t.viterbi(piece)...)
		}
	}
	return ids
}

// EncodeFlux tokenizes text the way ComfyUI does for Flux's T5-XXL: the
// text's tokens and the end token, padded with T5Pad to at least
// T5FluxLength tokens. Longer text is not truncated.
func (t *Tokenizer) EncodeFlux(text string) []int {
	ids := append(t.Encode(text), T5EndOfText)
	for len(ids) < T5FluxLength {
		ids = append(ids, T5Pad)
	}
	return ids
}

// nextSegment splits the leftmost added token (preferring the longest at a
// position), or the text before it, off the front of text.
func (t *Tokenizer) nextSegment(text string) (seg string, special bool, rest string) {
	pos, tok := len(text), ""
	for _, a := range t.added {
		if i := strings.Index(text[:min(len(text), pos+len(a))], a); i >= 0 && (i < pos || (i == pos && len(a) > len(tok))) {
			pos, tok = i, a
		}
	}
	if tok == "" {
		return text, false, ""
	}
	if pos == 0 {
		return tok, true, text[len(tok):]
	}
	return text[:pos], false, text[pos:]
}

func (t *Tokenizer) normalize(s string) string {
	s = t.charsmap.normalize(s)
	s = strings.TrimRightFunc(s, unicode.IsSpace)
	// Replace runs of 2+ spaces with one metaspace.
	var sb strings.Builder
	for i := 0; i < len(s); {
		if s[i] == ' ' {
			j := i
			for j < len(s) && s[j] == ' ' {
				j++
			}
			if j-i >= 2 {
				sb.WriteString(metaspace)
			} else {
				sb.WriteByte(' ')
			}
			i = j
			continue
		}
		sb.WriteByte(s[i])
		i++
	}
	return sb.String()
}

// pretokenize is the Metaspace pre-tokenizer.
func (t *Tokenizer) pretokenize(s string) []string {
	if s == "" {
		return nil
	}
	s = strings.ReplaceAll(s, " ", metaspace)
	if !strings.HasPrefix(s, metaspace) {
		s = metaspace + s
	}
	// Split before each metaspace (tokenizers' MergedWithNext).
	var pieces []string
	for s != "" {
		i := strings.Index(s[len(metaspace):], metaspace)
		if i < 0 {
			pieces = append(pieces, s)
			break
		}
		pieces = append(pieces, s[:len(metaspace)+i])
		s = s[len(metaspace)+i:]
	}
	return pieces
}

// viterbi segments s into vocab pieces with the highest total score. Ties go
// to the path whose last piece starts earliest, as in tokenizers' Lattice.
func (t *Tokenizer) viterbi(s string) []int {
	// best[e] is the best path covering s[:e]; e is a rune boundary.
	best := make([]node, len(s)+1)
	reached := make([]bool, len(s)+1)
	reached[0] = true
	for b := 0; b < len(s); {
		_, runeLen := utf8.DecodeRuneInString(s[b:])
		if reached[b] {
			single := false
			for e := b + 1; e <= len(s) && e-b <= t.maxPiece; e++ {
				if e < len(s) && !utf8.RuneStart(s[e]) {
					continue
				}
				id, ok := t.pieces[s[b:e]]
				if !ok {
					continue
				}
				if e-b == runeLen {
					single = true
				}
				t.relax(best, reached, b, e, id, t.scores[id])
			}
			if !single {
				t.relax(best, reached, b, b+runeLen, t.unkID, t.unkScore)
			}
		}
		b += runeLen
	}

	var rev []int
	for e := len(s); e > 0; e = best[e].prev {
		rev = append(rev, best[e].id)
	}
	ids := make([]int, 0, len(rev))
	for i := len(rev) - 1; i >= 0; i-- {
		if rev[i] == t.unkID && len(ids) > 0 && ids[len(ids)-1] == t.unkID {
			continue // fuse runs of unknowns
		}
		ids = append(ids, rev[i])
	}
	return ids
}

// node is the last piece of the best path to some position.
type node struct {
	score float64
	prev  int // byte offset where the piece starts
	id    int
}

func (t *Tokenizer) relax(best []node, reached []bool, b, e, id int, score float64) {
	s := best[b].score + score
	if !reached[e] || s > best[e].score {
		best[e] = node{score: s, prev: b, id: id}
		reached[e] = true
	}
}
