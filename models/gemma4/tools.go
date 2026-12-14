package gemma4

import (
	"bytes"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"math/big"
	"slices"
	"strconv"
	"strings"

	"github.com/ahmedtd/ml/models/llm"
)

// Gemma 4 writes tools, their calls, and their results in a syntax of its
// own, which its chat template writes from JSON values: strings between
// <|"|> tokens, without escapes; objects with their keys sorted, as Jinja's
// dictsort does (ignoring case), and unquoted in calls; and numbers as
// Python writes them.

// quote is the token that strings are written between.
const quote = `<|"|>`

// value is a JSON value, with its objects' keys in order.
type value struct {
	kind  jsontext.Kind // 'n', 't', 'f', '"', '0', '{' or '['
	str   string        // a string, or a number as it was written
	keys  []string      // an object's keys
	elems []*value      // an object's values, or an array's elements
}

func parseValue(v jsontext.Value) (*value, error) {
	dec := jsontext.NewDecoder(bytes.NewReader(v))
	val, err := readValue(dec)
	if err != nil {
		return nil, err
	}
	if _, err := dec.ReadToken(); err != io.EOF {
		return nil, errors.New("gemma4: more than one JSON value")
	}
	return val, nil
}

func readValue(dec *jsontext.Decoder) (*value, error) {
	tok, err := dec.ReadToken()
	if err != nil {
		return nil, err
	}
	val := &value{kind: tok.Kind()}
	switch val.kind {
	case '"', '0':
		val.str = tok.String()
	case '{':
		for dec.PeekKind() != '}' {
			// A token is good only until the decoder's next call.
			tok, err := dec.ReadToken()
			if err != nil {
				return nil, err
			}
			key := tok.String()
			elem, err := readValue(dec)
			if err != nil {
				return nil, err
			}
			val.keys = append(val.keys, key)
			val.elems = append(val.elems, elem)
		}
		_, err = dec.ReadToken()
	case '[':
		for dec.PeekKind() != ']' {
			elem, err := readValue(dec)
			if err != nil {
				return nil, err
			}
			val.elems = append(val.elems, elem)
		}
		_, err = dec.ReadToken()
	}
	return val, err
}

// get returns an object's value for key, or nil, as Jinja's value[key] is
// undefined for anything else.
func (v *value) get(key string) *value {
	if v == nil || v.kind != '{' {
		return nil
	}
	if i := slices.Index(v.keys, key); i >= 0 {
		return v.elems[i]
	}
	return nil
}

func (v *value) isObject() bool { return v != nil && v.kind == '{' }

// truthy is whether Jinja takes v to be true.
func (v *value) truthy() bool {
	if v == nil {
		return false
	}
	switch v.kind {
	case 'n', 'f':
		return false
	case '"':
		return v.str != ""
	case '0':
		f, _ := strconv.ParseFloat(v.str, 64)
		return f != 0
	case '{', '[':
		return len(v.elems) > 0
	}
	return true
}

// text is v as Jinja's {{ v }} writes it.
func (v *value) text() string {
	switch {
	case v == nil:
		return ""
	case v.kind == '"':
		return v.str
	case v.kind == '0':
		return pythonNumber(v.str)
	}
	return pythonRepr(v)
}

// upper is v as Jinja's v | upper writes it.
func (v *value) upper() string { return strings.ToUpper(v.text()) }

// sorted returns the indices of an object's keys as dictsort orders them.
func (v *value) sorted() []int {
	idx := make([]int, len(v.keys))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int {
		return strings.Compare(strings.ToLower(v.keys[a]), strings.ToLower(v.keys[b]))
	})
	return idx
}

// pythonNumber writes a JSON number as Python does, once json.loads has
// read it: an int, or a float.
func pythonNumber(lit string) string {
	if !strings.ContainsAny(lit, ".eE") {
		if n, ok := new(big.Int).SetString(lit, 10); ok {
			return n.String()
		}
		return lit
	}
	f, err := strconv.ParseFloat(lit, 64)
	if err != nil {
		return lit
	}
	return pythonFloat(f)
}

// pythonFloat writes f as Python's repr does: the shortest digits that read
// back as f, in positional notation if the exponent is from -4 to 15.
func pythonFloat(f float64) string {
	s := strconv.FormatFloat(f, 'e', -1, 64) // [-]d[.ddd]e±dd
	sign := ""
	if s[0] == '-' {
		sign, s = "-", s[1:]
	}
	mant, exp, _ := strings.Cut(s, "e")
	digits := strings.Replace(mant, ".", "", 1)
	e, _ := strconv.Atoi(exp)
	point := e + 1 // where the point is in digits
	switch {
	case point <= -4 || point > 16:
		out := digits[:1]
		if len(digits) > 1 {
			out += "." + digits[1:]
		}
		es := "+"
		if e < 0 {
			es, e = "-", -e
		}
		return fmt.Sprintf("%s%se%s%02d", sign, out, es, e)
	case point <= 0:
		return sign + "0." + strings.Repeat("0", -point) + digits
	case point >= len(digits):
		return sign + digits + strings.Repeat("0", point-len(digits)) + ".0"
	default:
		return sign + digits[:point] + "." + digits[point:]
	}
}

// pythonRepr writes v as Python's repr does, roughly; it's for what
// templates write that they don't expect, such as a list of types.
func pythonRepr(v *value) string {
	switch v.kind {
	case 'n':
		return "None"
	case 't':
		return "True"
	case 'f':
		return "False"
	case '"':
		return "'" + strings.ReplaceAll(strings.ReplaceAll(v.str, `\`, `\\`), "'", `\'`) + "'"
	case '0':
		return pythonNumber(v.str)
	case '[':
		var parts []string
		for _, e := range v.elems {
			parts = append(parts, pythonRepr(e))
		}
		return "[" + strings.Join(parts, ", ") + "]"
	}
	var parts []string
	for i, k := range v.keys {
		parts = append(parts, pythonRepr(&value{kind: '"', str: k})+": "+pythonRepr(v.elems[i]))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// formatArgument writes a value as the template's format_argument does.
func formatArgument(b *strings.Builder, v *value, escapeKeys bool) {
	switch v.kind {
	case 'n':
		b.WriteString("null")
	case '"':
		b.WriteString(quote + v.str + quote)
	case 't':
		b.WriteString("true")
	case 'f':
		b.WriteString("false")
	case '0':
		b.WriteString(pythonNumber(v.str))
	case '{':
		b.WriteByte('{')
		for n, i := range v.sorted() {
			if n > 0 {
				b.WriteByte(',')
			}
			if escapeKeys {
				b.WriteString(quote + v.keys[i] + quote)
			} else {
				b.WriteString(v.keys[i])
			}
			b.WriteByte(':')
			formatArgument(b, v.elems[i], escapeKeys)
		}
		b.WriteByte('}')
	case '[':
		b.WriteByte('[')
		for i, e := range v.elems {
			if i > 0 {
				b.WriteByte(',')
			}
			formatArgument(b, e, escapeKeys)
		}
		b.WriteByte(']')
	}
}

// writeRequired writes a schema's required properties.
func writeRequired(b *strings.Builder, required *value) {
	b.WriteString("required:[")
	if required != nil {
		for i, r := range required.elems {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(quote + r.text() + quote)
		}
	}
	b.WriteString("]")
}

var standardKeys = []string{"description", "type", "properties", "required", "nullable"}

// formatParameters writes the properties of a schema as the template's
// format_parameters does. With filterKeys, the schema's own keywords are
// left out.
func formatParameters(b *strings.Builder, properties *value, filterKeys bool) {
	if !properties.isObject() {
		return
	}
	first := true
	for _, i := range properties.sorted() {
		key, v := properties.keys[i], properties.elems[i]
		if filterKeys && slices.Contains(standardKeys, key) {
			continue
		}
		if !first {
			b.WriteByte(',')
		}
		first = false
		b.WriteString(key + ":{")
		addComma := false
		comma := func() {
			if addComma {
				b.WriteByte(',')
			}
			addComma = true
		}
		if d := v.get("description"); d.truthy() {
			b.WriteString("description:" + quote + d.text() + quote)
			addComma = true
		}
		typ := v.get("type").upper()
		switch typ {
		case "STRING":
			if enum := v.get("enum"); enum.truthy() {
				comma()
				b.WriteString("enum:")
				formatArgument(b, enum, true)
			}
		case "ARRAY":
			if items := v.get("items"); items.isObject() && items.truthy() {
				comma()
				b.WriteString("items:{")
				firstItem := true
				for _, j := range items.sorted() {
					ik, iv := items.keys[j], items.elems[j]
					if iv.kind == 'n' {
						continue
					}
					if !firstItem {
						b.WriteByte(',')
					}
					firstItem = false
					switch ik {
					case "properties":
						b.WriteString("properties:{")
						formatParameters(b, iv, false)
						b.WriteString("}")
					case "required":
						writeRequired(b, iv)
					case "type":
						b.WriteString("type:")
						if iv.kind == '"' {
							formatArgument(b, &value{kind: '"', str: iv.upper()}, true)
						} else {
							up := &value{kind: '['}
							for _, e := range iv.elems {
								up.elems = append(up.elems, &value{kind: '"', str: e.upper()})
							}
							formatArgument(b, up, true)
						}
					default:
						b.WriteString(ik + ":")
						formatArgument(b, iv, true)
					}
				}
				b.WriteString("}")
			}
		}
		if v.get("nullable").truthy() {
			comma()
			b.WriteString("nullable:true")
		}
		if typ == "OBJECT" {
			comma()
			b.WriteString("properties:{")
			if p := v.get("properties"); p.isObject() {
				formatParameters(b, p, false)
			} else {
				formatParameters(b, v, true)
			}
			b.WriteString("}")
			if r := v.get("required"); r.truthy() {
				comma()
				writeRequired(b, r)
			}
		}
		comma()
		b.WriteString("type:" + quote + typ + quote + "}")
	}
}

// writeDeclaration writes a tool as the template's
// format_function_declaration does.
func writeDeclaration(b *strings.Builder, t llm.ToolSpec) error {
	b.WriteString("<|tool>declaration:" + t.Name + "{description:" + quote + t.Description + quote)
	if len(t.Parameters) != 0 {
		params, err := parseValue(t.Parameters)
		if err != nil {
			return fmt.Errorf("gemma4: parameters of tool %s: %w", t.Name, err)
		}
		if params.truthy() {
			b.WriteString(",parameters:{")
			if p := params.get("properties"); p.truthy() {
				b.WriteString("properties:{")
				formatParameters(b, p, false)
				b.WriteString("},")
			}
			if r := params.get("required"); r.truthy() {
				writeRequired(b, r)
				b.WriteString(",")
			}
			if typ := params.get("type"); typ.truthy() {
				b.WriteString("type:" + quote + typ.upper() + quote + "}")
			}
		}
	}
	b.WriteString("}<tool|>")
	return nil
}

// writeToolCall writes a tool call as the template does.
func writeToolCall(b *strings.Builder, tc llm.ToolCall) error {
	b.WriteString("<|tool_call>call:" + tc.Name + "{")
	if len(tc.Arguments) != 0 {
		args, err := parseValue(tc.Arguments)
		if err != nil {
			return fmt.Errorf("gemma4: arguments of call of %s: %w", tc.Name, err)
		}
		switch args.kind {
		case 'n':
		case '{':
			for n, i := range args.sorted() {
				if n > 0 {
					b.WriteByte(',')
				}
				b.WriteString(args.keys[i] + ":")
				formatArgument(b, args.elems[i], false)
			}
		default:
			return fmt.Errorf("gemma4: arguments of call of %s aren't an object", tc.Name)
		}
	}
	b.WriteString("}<tool_call|>")
	return nil
}

// writeToolResponse writes a tool's result as the template does.
func writeToolResponse(b *strings.Builder, name, content string) {
	b.WriteString("<|tool_response>response:" + name + "{value:" + quote + content + quote + "}<tool_response|>")
}

// ParseToolCall reads a tool call as Gemma 4 writes it between <|tool_call>
// and <tool_call|>: call:name{key:value,...}, its arguments in the syntax
// that the chat template writes them in.
func ParseToolCall(text string) (llm.ToolCall, error) {
	p := &callParser{s: strings.TrimSpace(text)}
	rest, ok := strings.CutPrefix(p.s, "call:")
	if !ok {
		return llm.ToolCall{}, errors.New("gemma4: tool call doesn't start with call:")
	}
	name, rest, ok := strings.Cut(rest, "{")
	name = strings.TrimSpace(name)
	if !ok || name == "" {
		return llm.ToolCall{}, errors.New("gemma4: tool call without a name and arguments")
	}
	p.s = "{" + rest
	var out bytes.Buffer
	p.enc = jsontext.NewEncoder(&out)
	if err := p.value(); err != nil {
		return llm.ToolCall{}, fmt.Errorf("gemma4: arguments of call of %s: %w", name, err)
	}
	if p.skipSpace(); p.s != "" {
		return llm.ToolCall{}, fmt.Errorf("gemma4: call of %s: %q after the arguments", name, p.s)
	}
	return llm.ToolCall{Name: name, Arguments: bytes.TrimSpace(out.Bytes())}, nil
}

// callParser reads a value of a tool call, writing it as JSON.
type callParser struct {
	s   string // what's left to read
	enc *jsontext.Encoder
}

func (p *callParser) skipSpace() { p.s = strings.TrimLeft(p.s, " \t\r\n") }

// str reads a string between quotes.
func (p *callParser) str() (string, error) {
	rest := p.s[len(quote):]
	s, rest, ok := strings.Cut(rest, quote)
	if !ok {
		return "", errors.New("unterminated string")
	}
	p.s = rest
	return s, nil
}

func (p *callParser) value() error {
	p.skipSpace()
	switch {
	case strings.HasPrefix(p.s, quote):
		s, err := p.str()
		if err != nil {
			return err
		}
		return p.enc.WriteToken(jsontext.String(s))
	case strings.HasPrefix(p.s, "{"):
		p.s = p.s[1:]
		if err := p.enc.WriteToken(jsontext.BeginObject); err != nil {
			return err
		}
		for first := true; ; first = false {
			p.skipSpace()
			if strings.HasPrefix(p.s, "}") {
				p.s = p.s[1:]
				return p.enc.WriteToken(jsontext.EndObject)
			}
			if !first {
				if !strings.HasPrefix(p.s, ",") {
					return fmt.Errorf("expected , or } at %q", p.s)
				}
				p.s = p.s[1:]
				p.skipSpace()
			}
			var key string
			if strings.HasPrefix(p.s, quote) {
				var err error
				if key, err = p.str(); err != nil {
					return err
				}
			} else {
				var ok bool
				if key, p.s, ok = strings.Cut(p.s, ":"); !ok {
					return errors.New("key without a value")
				}
				p.s = ":" + p.s
				key = strings.TrimSpace(key)
			}
			if p.skipSpace(); !strings.HasPrefix(p.s, ":") {
				return fmt.Errorf("expected : at %q", p.s)
			}
			p.s = p.s[1:]
			if err := p.enc.WriteToken(jsontext.String(key)); err != nil {
				return err
			}
			if err := p.value(); err != nil {
				return err
			}
		}
	case strings.HasPrefix(p.s, "["):
		p.s = p.s[1:]
		if err := p.enc.WriteToken(jsontext.BeginArray); err != nil {
			return err
		}
		for first := true; ; first = false {
			p.skipSpace()
			if strings.HasPrefix(p.s, "]") {
				p.s = p.s[1:]
				return p.enc.WriteToken(jsontext.EndArray)
			}
			if !first {
				if !strings.HasPrefix(p.s, ",") {
					return fmt.Errorf("expected , or ] at %q", p.s)
				}
				p.s = p.s[1:]
			}
			if err := p.value(); err != nil {
				return err
			}
		}
	}
	// A literal: a number, true, false or null.
	n := strings.IndexAny(p.s, ",}] \t\r\n")
	if n < 0 {
		n = len(p.s)
	}
	lit := p.s[:n]
	p.s = p.s[n:]
	if lit == "" {
		return errors.New("missing value")
	}
	if err := p.enc.WriteValue(jsontext.Value(lit)); err != nil {
		return fmt.Errorf("value %q: %w", lit, err)
	}
	return nil
}
