// Package comfy reproduces how ComfyUI turns a prompt into text encoder
// inputs and outputs (comfy/sd1_clip.py): its prompt weighting syntax, its
// chunking of long prompts, and its interpolation of weighted tokens.
//
// Prompt syntax: "(text)" multiplies text's weight by 1.1, nesting
// compounds, and "(text:1.3)" sets the weight to 1.3. "\(" and "\)" are
// literal parentheses. Square brackets have no special meaning. ComfyUI's
// "embedding:name" references aren't supported.
package comfy

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

// Segment is a run of prompt text with one weight.
type Segment struct {
	Text   string
	Weight float64
}

// ParseWeights splits a prompt into weighted segments, as ComfyUI's
// escape_important, token_weights, and unescape_important do.
func ParseWeights(text string) []Segment {
	text = strings.ReplaceAll(text, `\)`, "\x00\x01")
	text = strings.ReplaceAll(text, `\(`, "\x00\x02")
	segs := tokenWeights(text, 1.0)
	for i := range segs {
		segs[i].Text = strings.ReplaceAll(segs[i].Text, "\x00\x01", ")")
		segs[i].Text = strings.ReplaceAll(segs[i].Text, "\x00\x02", "(")
	}
	return segs
}

// parseParentheses splits s into top-level parenthesized groups and the text
// between them. Unbalanced parentheses behave as in ComfyUI.
func parseParentheses(s string) []string {
	var result []string
	var cur strings.Builder
	nesting := 0
	for _, c := range s {
		switch {
		case c == '(':
			if nesting == 0 {
				if cur.Len() > 0 {
					result = append(result, cur.String())
				}
				cur.Reset()
			}
			cur.WriteRune(c)
			nesting++
		case c == ')':
			nesting--
			if nesting == 0 {
				cur.WriteRune(c)
				result = append(result, cur.String())
				cur.Reset()
			} else {
				cur.WriteRune(c)
			}
		default:
			cur.WriteRune(c)
		}
	}
	if cur.Len() > 0 {
		result = append(result, cur.String())
	}
	return result
}

func tokenWeights(s string, current float64) []Segment {
	var out []Segment
	for _, x := range parseParentheses(s) {
		if len(x) >= 2 && x[0] == '(' && x[len(x)-1] == ')' {
			x = x[1 : len(x)-1]
			weight := current * 1.1
			// rfind(":") > 0, then Python's float() on the rest.
			if i := strings.LastIndex(x, ":"); i > 0 {
				if w, ok := pythonFloat(x[i+1:]); ok {
					weight = w
					x = x[:i]
				}
			}
			out = append(out, tokenWeights(x, weight)...)
		} else {
			out = append(out, Segment{x, current})
		}
	}
	return out
}

// pythonFloat parses s as Python's float() does. Go's ParseFloat already
// accepts what Python does (including inf, nan, and underscores between
// digits), apart from surrounding whitespace, which Python ignores, and
// hexadecimal floats, which Python rejects.
func pythonFloat(s string) (float64, bool) {
	s = strings.TrimFunc(s, unicode.IsSpace)
	body := strings.TrimLeft(s, "+-")
	if len(body) > 1 && body[0] == '0' && (body[1] == 'x' || body[1] == 'X') {
		return 0, false
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		// Like Python, accept out-of-range values as ±inf.
		if ne, ok := err.(*strconv.NumError); ok && ne.Err == strconv.ErrRange {
			return f, true
		}
		return 0, false
	}
	return f, true
}

// Token is a token id with its prompt weight.
type Token struct {
	ID     int
	Weight float64
}

// TokenizerConfig describes a text encoder's input format, as ComfyUI's
// SDTokenizer does.
type TokenizerConfig struct {
	// Encode tokenizes text without start or end tokens.
	Encode func(text string) []int

	Start          int // start token, or -1 for none
	End            int // end token, or -1 for none
	Pad            int
	MaxLength      int // chunk length
	MinLength      int // pad the last chunk to at least this many tokens; 0 for no minimum
	PadToMaxLength bool
}

// maxWordLength is ComfyUI's max_word_length: a weighted segment with at
// least this many tokens may be split across chunks; a shorter one moves to
// the next chunk whole.
const maxWordLength = 8

// Tokenize turns a prompt into chunks of weighted tokens, as ComfyUI's
// SDTokenizer.tokenize_with_weights does: each weighted segment is tokenized
// separately, and the segments are packed into chunks of at most MaxLength
// tokens, each with the start and end tokens.
func Tokenize(text string, c TokenizerConfig) ([][]Token, error) {
	if err := checkEmbeddings(text); err != nil {
		return nil, err
	}
	var groups [][]Token
	for _, seg := range ParseWeights(text) {
		if seg.Text == "" {
			continue
		}
		var g []Token
		for _, id := range c.Encode(seg.Text) {
			g = append(g, Token{id, seg.Weight})
		}
		groups = append(groups, g)
	}

	hasEnd := 0
	if c.End >= 0 {
		hasEnd = 1
	}
	pad := func(batch []Token, n int) []Token {
		for range n {
			batch = append(batch, Token{c.Pad, 1})
		}
		return batch
	}
	newBatch := func() []Token {
		if c.Start >= 0 {
			return []Token{{c.Start, 1}}
		}
		return nil
	}

	var chunks [][]Token
	batch := newBatch()
	for _, g := range groups {
		isLarge := len(g) >= maxWordLength
		for len(g) > 0 {
			if len(g)+len(batch) > c.MaxLength-hasEnd {
				remaining := c.MaxLength - len(batch) - hasEnd
				if isLarge {
					// Split the segment and end the chunk.
					batch = append(batch, g[:remaining]...)
					if c.End >= 0 {
						batch = append(batch, Token{c.End, 1})
					}
					g = g[remaining:]
				} else {
					// End the chunk, and move the segment to the next.
					if c.End >= 0 {
						batch = append(batch, Token{c.End, 1})
					}
					if c.PadToMaxLength {
						batch = pad(batch, remaining)
					}
				}
				chunks = append(chunks, batch)
				batch = newBatch()
			} else {
				batch = append(batch, g...)
				g = nil
			}
		}
	}

	if c.End >= 0 {
		batch = append(batch, Token{c.End, 1})
	}
	if c.PadToMaxLength && len(batch) < c.MaxLength {
		batch = pad(batch, c.MaxLength-len(batch))
	}
	if len(batch) < c.MinLength {
		batch = pad(batch, c.MinLength-len(batch))
	}
	return append(chunks, batch), nil
}

// Unweighted returns the text that ComfyUI tokenizes for a prompt when the model
// doesn't support weights (disable_weights): parentheses are literal, with or
// without a backslash.
func Unweighted(text string) (string, error) {
	if err := checkEmbeddings(text); err != nil {
		return "", err
	}
	return strings.NewReplacer(`\)`, ")", `\(`, "(").Replace(text), nil
}

func checkEmbeddings(text string) error {
	if strings.HasPrefix(text, "embedding:") || strings.Contains(text, " embedding:") || strings.Contains(text, "\nembedding:") {
		return fmt.Errorf("comfy: embedding: references aren't supported")
	}
	return nil
}

// IDs returns the token ids of a chunk.
func IDs(chunk []Token) []int {
	ids := make([]int, len(chunk))
	for i, t := range chunk {
		ids[i] = t.ID
	}
	return ids
}

// HasWeights reports whether any token has a weight other than 1.
func HasWeights(chunks [][]Token) bool {
	for _, c := range chunks {
		for _, t := range c {
			if t.Weight != 1 {
				return true
			}
		}
	}
	return false
}

// EmptyTokens is ComfyUI's gen_empty_tokens: the start and end tokens, padded
// to length. Weighted tokens are interpolated against its encoding.
func EmptyTokens(c TokenizerConfig, length int) []int {
	var out []int
	if c.Start >= 0 {
		out = append(out, c.Start)
	}
	if c.End >= 0 {
		out = append(out, c.End)
	}
	for len(out) < length {
		out = append(out, c.Pad)
	}
	return out
}

// ApplyWeights moves each weighted token's encoding away from the empty
// prompt's encoding at the same position, as ComfyUI's encode_token_weights
// does:
//
//	z[j] = (z[j] - empty[j]) * weight[j] + empty[j]
//
// z and empty are (len(chunk), width), row-major.
func ApplyWeights(z, empty []float32, chunk []Token, width int) {
	for j, t := range chunk {
		if t.Weight == 1 {
			continue
		}
		w := float32(t.Weight)
		row, e := z[j*width:(j+1)*width], empty[j*width:(j+1)*width]
		for d := range row {
			row[d] = (row[d]-e[d])*w + e[d]
		}
	}
}
