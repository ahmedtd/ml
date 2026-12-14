package llm

import (
	"bytes"
	"encoding/json/jsontext"
	"fmt"
	"io"
	"strings"
)

// PythonJSON writes a JSON value as Hugging Face chat templates' tojson
// filter does, which is Python's json.dumps(v, ensure_ascii=False): with ", "
// between items and ": " after keys, keys in their order, and text other
// than ASCII as it is. Numbers are written as they are in v.
func PythonJSON(v jsontext.Value) (string, error) {
	var b strings.Builder
	// The containers that the next token is in, and how many tokens of
	// each, keys and values, have been written.
	type frame struct {
		object bool
		n      int
	}
	var stack []frame
	dec := jsontext.NewDecoder(bytes.NewReader(v))
	for {
		tok, err := dec.ReadToken()
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", fmt.Errorf("llm: %w", err)
		}
		kind := tok.Kind()
		if kind == '}' || kind == ']' {
			stack = stack[:len(stack)-1]
			b.WriteByte(byte(kind))
			if len(stack) > 0 {
				stack[len(stack)-1].n++
			}
			continue
		}
		if len(stack) > 0 {
			top := &stack[len(stack)-1]
			switch {
			case top.object && top.n%2 == 1:
				b.WriteString(": ")
			case top.n > 0:
				b.WriteString(", ")
			}
		}
		switch kind {
		case '{', '[':
			b.WriteByte(byte(kind))
			stack = append(stack, frame{object: kind == '{'})
			continue
		case '"':
			writePythonString(&b, tok.String())
		default:
			b.WriteString(tok.String())
		}
		if len(stack) > 0 {
			stack[len(stack)-1].n++
		}
	}
	return b.String(), nil
}

// writePythonString writes s quoted as json.dumps does with
// ensure_ascii=False.
func writePythonString(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			if r < 0x20 {
				fmt.Fprintf(b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}
