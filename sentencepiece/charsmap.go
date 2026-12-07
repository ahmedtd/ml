package sentencepiece

import (
	"encoding/binary"
	"fmt"
	"strings"

	"github.com/rivo/uniseg"
)

// charsmap is SentencePiece's precompiled normalization map: a Darts
// double-array trie from UTF-8 strings to offsets into a blob of
// NUL-terminated replacement strings.
//
// The serialized form is a little-endian uint32 byte length of the trie, the
// trie's uint32 units, then the replacement blob.
type charsmap struct {
	trie       []uint32
	normalized []byte
}

func parseCharsmap(b []byte) (*charsmap, error) {
	if len(b) < 4 {
		return nil, fmt.Errorf("precompiled charsmap is %d bytes", len(b))
	}
	n := int(binary.LittleEndian.Uint32(b))
	if n%4 != 0 || 4+n > len(b) {
		return nil, fmt.Errorf("precompiled charsmap trie size %d doesn't fit in %d bytes", n, len(b))
	}
	cm := &charsmap{trie: make([]uint32, n/4), normalized: b[4+n:]}
	for i := range cm.trie {
		cm.trie[i] = binary.LittleEndian.Uint32(b[4+4*i:])
	}
	if len(cm.trie) == 0 {
		return nil, fmt.Errorf("precompiled charsmap has an empty trie")
	}
	return cm, nil
}

// Darts unit fields.
func unitHasLeaf(u uint32) bool { return (u>>8)&1 == 1 }
func unitValue(u uint32) uint32 { return u & (1<<31 - 1) }
func unitLabel(u uint32) uint32 { return u & (1<<31 | 0xFF) }
func unitOffset(u uint32) int   { return int((u >> 10) << ((u & (1 << 9)) >> 6)) }

// firstPrefixMatch returns the value of the shortest prefix of key that is in
// the trie. (tokenizers takes the first result of a common-prefix search,
// which is the shortest; SentencePiece itself takes the longest. We match
// tokenizers.)
func (cm *charsmap) firstPrefixMatch(key string) (uint32, bool) {
	pos := unitOffset(cm.trie[0])
	for i := 0; i < len(key); i++ {
		c := key[i]
		if c == 0 {
			break
		}
		pos ^= int(c)
		if pos < 0 || pos >= len(cm.trie) {
			return 0, false
		}
		u := cm.trie[pos]
		if unitLabel(u) != uint32(c) {
			return 0, false
		}
		pos ^= unitOffset(u)
		if pos < 0 || pos >= len(cm.trie) {
			return 0, false
		}
		if unitHasLeaf(u) {
			return unitValue(cm.trie[pos]), true
		}
	}
	return 0, false
}

// transform returns the replacement for chunk, if the trie has one for a
// prefix of it. The replacement stands for the whole chunk.
func (cm *charsmap) transform(chunk string) (string, bool) {
	v, ok := cm.firstPrefixMatch(chunk)
	if !ok || int(v) >= len(cm.normalized) {
		return "", false
	}
	end := int(v)
	for end < len(cm.normalized) && cm.normalized[end] != 0 {
		end++
	}
	return string(cm.normalized[v:end]), true
}

// normalize applies the map the way tokenizers' Precompiled normalizer does:
// a grapheme cluster shorter than 6 bytes is looked up whole, and replaced
// whole if a prefix of it matches (which can drop combining marks: "Ａ́"
// becomes "A"). Otherwise each code point is looked up separately.
func (cm *charsmap) normalize(s string) string {
	var sb strings.Builder
	g := uniseg.NewGraphemes(s)
	for g.Next() {
		cluster := g.Str()
		if len(cluster) < 6 {
			if r, ok := cm.transform(cluster); ok {
				sb.WriteString(r)
				continue
			}
		}
		for _, c := range cluster {
			part := string(c)
			if r, ok := cm.transform(part); ok {
				sb.WriteString(r)
			} else {
				sb.WriteString(part)
			}
		}
	}
	return sb.String()
}
