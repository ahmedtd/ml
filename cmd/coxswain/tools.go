package main

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/google/jsonschema-go/jsonschema"
)

// Tool is something that a model can do by calling it.
type Tool interface {
	Describe() *ToolDescription
	// Call does it.  The model is told of an error.
	Call(ctx context.Context, env ToolEnv, input []byte) (ToolResult, error)
}

// ReviewedTool is a Tool whose calls have to be approved.
type ReviewedTool interface {
	Tool
	// Review says what a call would do, without doing it.  The call fails if
	// it returns an error, without anyone being asked.
	Review(env ToolEnv, input []byte) (Action, error)
}

// ToolEnv is what a conversation's tools work with.
type ToolEnv struct {
	// Dir is the conversation's current directory, which relative paths are
	// in, and commands start in.  It's for temporary files.
	Dir string
	// Vision is whether the model can see images.
	Vision bool
}

// ToolResult is what the model is told about a call.
type ToolResult struct {
	Text   string
	Images []llm.Image
}

// Action is what a call of a ReviewedTool would do.
type Action struct {
	// Detail is all of it, such as a command, or the difference that it
	// would make to a file.
	Detail string
	// Justification is the model's explanation of why.
	Justification string
	// Facts are what the tool has found out that matters to whether it
	// should be approved, and that Detail doesn't show.
	Facts []string
}

type ToolDescription struct {
	Name         string
	Description  string
	InputSchema  *jsonschema.Schema
	OutputSchema *jsonschema.Schema
}

// schemaFor returns the schema of a tool's input, T.
func schemaFor[T any]() *jsonschema.Schema {
	s, err := jsonschema.For[T](&jsonschema.ForOptions{})
	if err != nil {
		panic("error getting schema: " + err.Error())
	}
	return s
}

// parseInput reads a tool's input.
func parseInput[T any](input []byte) (T, error) {
	var in T
	if err := json.Unmarshal(input, &in); err != nil {
		return in, fmt.Errorf("the arguments aren't right: %w", err)
	}
	return in, nil
}

func toolSpecs(tools []Tool) ([]llm.ToolSpec, error) {
	var specs []llm.ToolSpec
	for _, tool := range tools {
		info := tool.Describe()
		params, err := json.Marshal(info.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("while marshaling input schema of tool %s: %w", info.Name, err)
		}
		specs = append(specs, llm.ToolSpec{
			Name:        info.Name,
			Description: info.Description,
			Parameters:  params,
		})
	}
	return specs, nil
}

// indentJSON returns v with indentation, for people.
func indentJSON(v jsontext.Value) string {
	v = v.Clone()
	if err := v.Indent(); err != nil {
		return string(v)
	}
	return string(v)
}

// path returns the absolute path that a tool's input names.
func (env ToolEnv) path(name string) (string, error) {
	if name == "" {
		return "", errors.New("the path is empty")
	}
	if rest, ok := strings.CutPrefix(name, "~"); ok && (rest == "" || rest[0] == '/') {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		name = filepath.Join(home, rest)
	}
	if !filepath.IsAbs(name) {
		name = filepath.Join(env.Dir, name)
	}
	return filepath.Clean(name), nil
}

// visible returns s with the characters that can't be seen, but that can change
// how the rest looks, written as escapes: control characters, which a terminal
// obeys, and those that reorder or hide text.  So what's approved is what it
// looks like.
func visible(s string) string {
	var b strings.Builder
	for i, r := range s {
		switch {
		case r == '\n' || r == '\t':
			b.WriteRune(r)
		case r == utf8.RuneError && !strings.HasPrefix(s[i:], "\uFFFD"):
			fmt.Fprintf(&b, `\x%02x`, s[i])
		case unicode.IsControl(r) && r < 0x80:
			fmt.Fprintf(&b, `\x%02x`, r)
		case unicode.IsControl(r) || unicode.Is(unicode.Cf, r) || r == '\u2028' || r == '\u2029' || unicode.Is(unicode.Zs, r) && r != ' ':
			if r > 0xffff {
				fmt.Fprintf(&b, `\U%08x`, r)
			} else {
				fmt.Fprintf(&b, `\u%04x`, r)
			}
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}
