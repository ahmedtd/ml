package bpe

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
)

// byteLevel is BPE over bytes, as GPT-2 and its successors do it: a piece of
// text becomes one symbol per UTF-8 byte, in GPT-2's printable byte alphabet,
// and adjacent symbols are merged in order of rank.  It's safe for concurrent
// use.
type byteLevel struct {
	vocab map[string]int
	ranks map[[2]string]int
	// byteRunes[b] is the GPT-2 alphabet symbol for byte b.
	byteRunes [256]string
	// endOfWord is appended to a piece's last symbol.  It may be empty.
	endOfWord string
	// ignoreMerges makes a piece that's in the vocab one token, without
	// merging its symbols, as HF's BPE ignore_merges does.
	ignoreMerges bool
	// tokens[id] is the bytes of the token with that id, for decoding.
	tokens [][]byte

	mu    sync.Mutex
	cache map[string][]int
}

// newByteLevel makes a byteLevel from the contents of HF's vocab.json and
// merges.txt.
func newByteLevel(vocabJSON, mergesTxt []byte, endOfWord string) (*byteLevel, error) {
	t := &byteLevel{
		ranks:     map[[2]string]int{},
		endOfWord: endOfWord,
		cache:     map[string][]int{},
	}
	if err := json.Unmarshal(vocabJSON, &t.vocab); err != nil {
		return nil, fmt.Errorf("parsing vocab: %w", err)
	}

	s := bufio.NewScanner(bytes.NewReader(mergesTxt))
	for line := 0; s.Scan(); line++ {
		if line == 0 && strings.HasPrefix(s.Text(), "#version") || s.Text() == "" {
			continue
		}
		a, b, ok := strings.Cut(s.Text(), " ")
		if !ok {
			return nil, fmt.Errorf("merges line %d: %q is not a pair", line+1, s.Text())
		}
		// Having every merge's result in the vocab, and every byte (below),
		// means that any text can be encoded.
		if _, ok := t.vocab[a+b]; !ok {
			return nil, fmt.Errorf("merges line %d: %q is not in the vocab", line+1, a+b)
		}
		pair := [2]string{a, b}
		if _, dup := t.ranks[pair]; !dup {
			t.ranks[pair] = len(t.ranks)
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}

	runeBytes := map[rune]byte{}
	for b, r := range gpt2ByteRunes() {
		t.byteRunes[b] = string(r)
		runeBytes[r] = byte(b)
		for _, sym := range []string{string(r), string(r) + endOfWord} {
			if _, ok := t.vocab[sym]; !ok {
				return nil, fmt.Errorf("vocab is missing byte symbol %q", sym)
			}
		}
	}

	t.tokens = make([][]byte, len(t.vocab))
	for sym, id := range t.vocab {
		if id < 0 || id >= len(t.vocab) || t.tokens[id] != nil {
			return nil, fmt.Errorf("vocab ids aren't 0 to %d", len(t.vocab)-1)
		}
		var bs []byte
		for _, r := range strings.TrimSuffix(sym, endOfWord) {
			b, ok := runeBytes[r]
			if !ok {
				return nil, fmt.Errorf("vocab symbol %q has %q, which isn't a byte", sym, r)
			}
			bs = append(bs, b)
		}
		if endOfWord != "" && strings.HasSuffix(sym, endOfWord) {
			bs = append(bs, ' ')
		}
		t.tokens[id] = bs
	}
	return t, nil
}

// decode returns the bytes of a token in the vocab. A token with the
// end-of-word marker ends in a space.
func (t *byteLevel) decode(id int) []byte { return t.tokens[id] }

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

// encode tokenizes one pre-tokenized piece, which must not be empty.  The
// result is shared, so it must not be modified.
func (t *byteLevel) encode(piece string) []int {
	t.mu.Lock()
	ids, ok := t.cache[piece]
	t.mu.Unlock()
	if ok {
		return ids
	}

	syms := make([]string, 0, len(piece))
	for i := 0; i < len(piece); i++ {
		syms = append(syms, t.byteRunes[piece[i]])
	}
	syms[len(syms)-1] += t.endOfWord
	if t.ignoreMerges {
		if id, ok := t.vocab[strings.Join(syms, "")]; ok {
			ids = []int{id}
			t.mu.Lock()
			if len(t.cache) < 1<<16 {
				t.cache[piece] = ids
			}
			t.mu.Unlock()
			return ids
		}
	}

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
		ids[i] = t.vocab[s]
	}

	t.mu.Lock()
	if len(t.cache) < 1<<16 {
		t.cache[piece] = ids
	}
	t.mu.Unlock()
	return ids
}
