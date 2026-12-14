package bpe

import (
	"container/heap"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"unicode/utf8"
)

// GemmaTokenizer is the SentencePiece-style BPE tokenizer of Gemma 4, read
// from the model's tokenizer.json.  It matches the HF tokenizers
// implementation:
//
//  1. Split out the added tokens, such as <|turn>.
//  2. Replace each space in the rest with ▁.
//  3. Start from one symbol per character.  A character that isn't in the
//     vocab becomes one <0xXX> token per UTF-8 byte (byte fallback).
//  4. Repeatedly merge the adjacent pair with the lowest rank, leftmost
//     first.
//
// There is no pre-splitting into words (the file's Split on spaces runs
// after the spaces have become ▁, so never splits), so step 4 runs over the
// whole text between added tokens.
//
// It's safe for concurrent use.
type GemmaTokenizer struct {
	vocab map[string]int
	// merges maps a pair of ids to its rank and merged id.
	merges map[[2]int32]gemmaMerge
	// added holds the added tokens, longest first, for splitting.
	added   []string
	addedID map[string]int
	// byteID[b] is the id of <0xXX>.
	byteID [256]int
	// tokens[id] is the text of a token, as Decode writes it.
	tokens [][]byte
}

type gemmaMerge struct {
	rank int32
	id   int32
}

// Gemma's fixed special tokens.
const (
	GemmaPad = 0
	GemmaEOS = 1
	GemmaBOS = 2
)

// LoadGemmaTokenizer reads tokenizer.json from a Gemma 4 model directory.
func LoadGemmaTokenizer(path string) (*GemmaTokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t, err := newGemmaTokenizer(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return t, nil
}

func newGemmaTokenizer(data []byte) (*GemmaTokenizer, error) {
	var file struct {
		Normalizer struct {
			Type    string
			Pattern struct{ String string }
			Content string
		}
		Model struct {
			Type         string
			ByteFallback bool `json:"byte_fallback"`
			Vocab        map[string]int
			Merges       [][2]string
		}
		AddedTokens []struct {
			ID         int
			Content    string
			Special    bool
			Normalized bool
			Lstrip     bool
			Rstrip     bool
		} `json:"added_tokens"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, err
	}
	n := file.Normalizer
	if n.Type != "Replace" || n.Pattern.String != " " || n.Content != "▁" {
		return nil, fmt.Errorf("unexpected normalizer %+v", n)
	}
	if file.Model.Type != "BPE" || !file.Model.ByteFallback {
		return nil, fmt.Errorf("model is %s with byte_fallback %v, want BPE with byte fallback", file.Model.Type, file.Model.ByteFallback)
	}

	var added []gemmaAdded
	for _, a := range file.AddedTokens {
		if a.Normalized || a.Lstrip || a.Rstrip {
			return nil, fmt.Errorf("added token %q has flags this tokenizer doesn't implement", a.Content)
		}
		added = append(added, gemmaAdded{a.Content, a.ID})
	}
	return buildGemmaTokenizer(file.Model.Vocab, file.Model.Merges, added)
}

// NewGemmaTokenizerGGUF makes a Gemma 4 tokenizer from the vocab of a GGUF
// file, as llama.cpp converts it: tokenizer.ggml.tokens, merges ("a b") and
// token_type, whose control (3) and user-defined (4) tokens are the added
// tokens, recognized in text.  Its merges may differ from those of the
// model's tokenizer.json, as llama.cpp's converter adds some; the tokenizer
// matches llama.cpp's.
func NewGemmaTokenizerGGUF(tokens, merges []string, types []int64) (*GemmaTokenizer, error) {
	if len(types) != len(tokens) {
		return nil, fmt.Errorf("%d token types for %d tokens", len(types), len(tokens))
	}
	vocab := make(map[string]int, len(tokens))
	var added []gemmaAdded
	for id, tok := range tokens {
		if _, dup := vocab[tok]; dup {
			return nil, fmt.Errorf("token %q appears twice", tok)
		}
		vocab[tok] = id
		if types[id] == 3 || types[id] == 4 {
			added = append(added, gemmaAdded{tok, id})
		}
	}
	pairs := make([][2]string, len(merges))
	for i, m := range merges {
		// Tokens have ▁ for spaces, so the first space after the first
		// character is the separator.
		j := strings.IndexByte(m[min(1, len(m)):], ' ') + 1
		if j <= 0 {
			return nil, fmt.Errorf("merge %d (%q) isn't two tokens", i, m)
		}
		pairs[i] = [2]string{m[:j], m[j+1:]}
	}
	return buildGemmaTokenizer(vocab, pairs, added)
}

type gemmaAdded struct {
	content string
	id      int
}

func buildGemmaTokenizer(vocab map[string]int, merges [][2]string, added []gemmaAdded) (*GemmaTokenizer, error) {
	t := &GemmaTokenizer{
		vocab:   vocab,
		merges:  make(map[[2]int32]gemmaMerge, len(merges)),
		addedID: map[string]int{},
	}
	t.tokens = make([][]byte, len(t.vocab))
	for sym, id := range t.vocab {
		if id < 0 || id >= len(t.vocab) || t.tokens[id] != nil {
			return nil, fmt.Errorf("vocab ids aren't 0 to %d", len(t.vocab)-1)
		}
		t.tokens[id] = []byte(strings.ReplaceAll(sym, "▁", " "))
	}
	for b := range 256 {
		id, ok := t.vocab[fmt.Sprintf("<0x%02X>", b)]
		if !ok {
			return nil, fmt.Errorf("vocab is missing byte token <0x%02X>", b)
		}
		t.byteID[b] = id
		t.tokens[id] = []byte{byte(b)}
	}
	for rank, m := range merges {
		a, aok := t.vocab[m[0]]
		b, bok := t.vocab[m[1]]
		ab, abok := t.vocab[m[0]+m[1]]
		if !aok || !bok || !abok {
			return nil, fmt.Errorf("merge %d (%q, %q) isn't in the vocab", rank, m[0], m[1])
		}
		pair := [2]int32{int32(a), int32(b)}
		if _, dup := t.merges[pair]; !dup {
			t.merges[pair] = gemmaMerge{int32(rank), int32(ab)}
		}
	}
	for _, a := range added {
		if a.id < 0 || a.id >= len(t.tokens) {
			return nil, fmt.Errorf("added token %q has id %d, outside the vocab", a.content, a.id)
		}
		t.added = append(t.added, a.content)
		t.addedID[a.content] = a.id
		t.tokens[a.id] = []byte(a.content)
	}
	// At a position where two added tokens match, the longer wins.
	slices.SortStableFunc(t.added, func(a, b string) int { return len(b) - len(a) })
	return t, nil
}

// VocabSize is the number of token ids.
func (t *GemmaTokenizer) VocabSize() int { return len(t.tokens) }

// Token returns the id of a token in the vocab, such as "<turn|>".
func (t *GemmaTokenizer) Token(name string) (int, bool) {
	id, ok := t.vocab[name]
	return id, ok
}

// Encode tokenizes text.  It adds no <bos>; Gemma's chat template does that.
// Added tokens, such as <|turn>, are recognized in text.
func (t *GemmaTokenizer) Encode(text string) []int {
	text = strings.ToValidUTF8(text, "�")
	var ids []int
	for text != "" {
		chunk, rest, special := SpecialTokensChunker(text, t.added)
		text = rest
		if special {
			ids = append(ids, t.addedID[chunk])
			continue
		}
		ids = t.encode(ids, strings.ReplaceAll(chunk, " ", "▁"))
	}
	return ids
}

// gemmaSymbol is a symbol of the text being merged, in a linked list.
type gemmaSymbol struct {
	id         int32
	prev, next int // -1 at the ends
	gone       bool
}

// gemmaCandidate is a possible merge of symbol pos with the one after it.
type gemmaCandidate struct {
	rank, pos int
	// left and right are the ids it was found for; if either symbol has
	// changed since, the candidate is stale.
	left, right int32
}

type gemmaQueue []gemmaCandidate

func (q gemmaQueue) Len() int { return len(q) }
func (q gemmaQueue) Less(i, j int) bool {
	return q[i].rank < q[j].rank || q[i].rank == q[j].rank && q[i].pos < q[j].pos
}
func (q gemmaQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *gemmaQueue) Push(x any)   { *q = append(*q, x.(gemmaCandidate)) }
func (q *gemmaQueue) Pop() any {
	old := *q
	c := old[len(old)-1]
	*q = old[:len(old)-1]
	return c
}

// encode appends the BPE tokens of normalized text s to ids.
func (t *GemmaTokenizer) encode(ids []int, s string) []int {
	syms := make([]gemmaSymbol, 0, len(s))
	for i, r := range s {
		size := utf8.RuneLen(r)
		if id, ok := t.vocab[s[i:i+size]]; ok {
			syms = append(syms, gemmaSymbol{id: int32(id)})
			continue
		}
		for _, b := range []byte(s[i : i+size]) {
			syms = append(syms, gemmaSymbol{id: int32(t.byteID[b])})
		}
	}
	for i := range syms {
		syms[i].prev, syms[i].next = i-1, i+1
	}
	if len(syms) > 0 {
		syms[len(syms)-1].next = -1
	}

	var q gemmaQueue
	consider := func(pos int) {
		next := syms[pos].next
		if next < 0 {
			return
		}
		pair := [2]int32{syms[pos].id, syms[next].id}
		if m, ok := t.merges[pair]; ok {
			heap.Push(&q, gemmaCandidate{int(m.rank), pos, pair[0], pair[1]})
		}
	}
	for i := range syms {
		consider(i)
	}
	for q.Len() > 0 {
		c := heap.Pop(&q).(gemmaCandidate)
		left := &syms[c.pos]
		if left.gone || left.id != c.left || left.next < 0 {
			continue
		}
		right := &syms[left.next]
		if right.id != c.right {
			continue
		}
		left.id = t.merges[[2]int32{c.left, c.right}].id
		right.gone = true
		left.next = right.next
		if right.next >= 0 {
			syms[right.next].prev = c.pos
		}
		if left.prev >= 0 {
			consider(left.prev)
		}
		consider(c.pos)
	}
	for i := 0; i >= 0 && i < len(syms); i = syms[i].next {
		ids = append(ids, int(syms[i].id))
	}
	return ids
}

// Decode returns the text of tokens.  It's the bytes the tokens stand for,
// which needn't be valid UTF-8: a character can be split between byte
// tokens.  Added tokens, such as <turn|>, are written out; ids outside the
// vocab are skipped.
func (t *GemmaTokenizer) Decode(tokens []int) []byte {
	var out []byte
	for _, id := range tokens {
		if 0 <= id && id < len(t.tokens) {
			out = append(out, t.tokens[id]...)
		}
	}
	return out
}
