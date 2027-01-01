package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"image"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/aymanbagabas/go-udiff"
)

// ReadFileTool reads files.  It doesn't have to be approved.
type ReadFileTool struct{}

var _ Tool = ReadFileTool{}

type ReadFileInput struct {
	Path   string `json:"path" jsonschema:"the file, or a directory to list; relative paths are in the current directory, which is the scratch directory"`
	Offset int    `json:"offset,omitempty" jsonschema:"for text, the number of the first line to read, from 1"`
	Limit  int    `json:"limit,omitempty" jsonschema:"for text, the most lines to read; 400 if it's left out"`
}

const ReadFileToolDescription = `Read a file, or list a directory.

* Text comes with a number and a tab before each line, which aren't in the file.  Long files come in parts: use offset to go on.
* Images (PNG, JPEG, GIF) are shown to you, if you can see them.
`

func (ReadFileTool) Describe() *ToolDescription {
	return &ToolDescription{
		Name:        "read_file",
		Description: ReadFileToolDescription,
		InputSchema: schemaFor[ReadFileInput](),
	}
}

// fileType is a kind of file that read_file can read.
type fileType struct {
	// match reports whether a file is one, from its first bytes.
	match func(head []byte) bool
	// read reads it.  path is to name it by.
	read func(env ToolEnv, f *os.File, path string, in ReadFileInput) (ToolResult, error)
}

// headSize is how many bytes a fileType is matched by.
const headSize = 8 << 10

// fileTypes are the kinds of files there are, the first that matches being
// used.
var fileTypes = []fileType{
	{isImage, readImage},
	{isText, readText},
}

func (ReadFileTool) Call(ctx context.Context, env ToolEnv, input []byte) (ToolResult, error) {
	in, err := parseInput[ReadFileInput](input)
	if err != nil {
		return ToolResult{}, err
	}
	path, err := env.path(in.Path)
	if err != nil {
		return ToolResult{}, err
	}
	// Before opening it, which waits, for a named pipe.
	st, err := os.Stat(path)
	if err != nil {
		return ToolResult{}, err
	}
	if st.IsDir() {
		return listDir(path)
	}
	if !st.Mode().IsRegular() {
		return ToolResult{}, fmt.Errorf("%s isn't a regular file", path)
	}
	f, err := os.Open(path)
	if err != nil {
		return ToolResult{}, err
	}
	defer f.Close()
	head := make([]byte, headSize)
	n, err := io.ReadFull(f, head)
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return ToolResult{}, err
	}
	head = head[:n]
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return ToolResult{}, err
	}
	for _, t := range fileTypes {
		if t.match(head) {
			return t.read(env, f, path, in)
		}
	}
	return ToolResult{}, fmt.Errorf("%s (%d bytes) isn't text, or an image that can be read", path, st.Size())
}

// maxDirEntries is the most entries of a directory that are listed.
const maxDirEntries = 500

func listDir(path string) (ToolResult, error) {
	entries, err := os.ReadDir(path)
	if err != nil {
		return ToolResult{}, err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%s is a directory, with %d entries\n", path, len(entries))
	for i, e := range entries {
		if i == maxDirEntries {
			b.WriteString("(and more)\n")
			break
		}
		b.WriteString(e.Name())
		if e.IsDir() {
			b.WriteString("/")
		}
		b.WriteString("\n")
	}
	return ToolResult{Text: b.String()}, nil
}

func isImage(head []byte) bool {
	for _, magic := range []string{"\x89PNG\r\n\x1a\n", "\xff\xd8\xff", "GIF87a", "GIF89a"} {
		if bytes.HasPrefix(head, []byte(magic)) {
			return true
		}
	}
	return false
}

// maxImageBytes is the largest image file that's read.
const maxImageBytes = 20 << 20

func readImage(env ToolEnv, f *os.File, path string, in ReadFileInput) (ToolResult, error) {
	if !env.Vision {
		return ToolResult{}, fmt.Errorf("%s is an image, which you can't see", path)
	}
	data, err := io.ReadAll(io.LimitReader(f, maxImageBytes+1))
	if err != nil {
		return ToolResult{}, err
	}
	if len(data) > maxImageBytes {
		return ToolResult{}, fmt.Errorf("%s is an image of more than %d MiB", path, maxImageBytes>>20)
	}
	cfg, kind, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return ToolResult{}, fmt.Errorf("%s: %w", path, err)
	}
	return ToolResult{
		Text:   fmt.Sprintf("%s is this %s image, %d×%d", path, kind, cfg.Width, cfg.Height),
		Images: []llm.Image{data},
	}, nil
}

// isText reports whether a file is UTF-8 text, as far as head shows.
func isText(head []byte) bool {
	if bytes.IndexByte(head, 0) >= 0 {
		return false
	}
	// The last character may be cut off.
	for i := 0; i < utf8.UTFMax && len(head) > 0 && !utf8.Valid(head); i++ {
		head = head[:len(head)-1]
	}
	return utf8.Valid(head)
}

const (
	// defaultLines is how many lines are read, if the model doesn't say.
	defaultLines = 400
	// maxTextBytes bounds the text that's read at once, and maxLineBytes the
	// part of each line.
	maxTextBytes = 20000
	maxLineBytes = 2000
)

func readText(env ToolEnv, f *os.File, path string, in ReadFileInput) (ToolResult, error) {
	first := max(in.Offset, 1)
	limit := in.Limit
	if limit <= 0 {
		limit = defaultLines
	}
	var b strings.Builder
	r := bufio.NewReader(f)
	n, last := 0, 0 // lines there are, and the last that's in b
	full := false
	for {
		line, size, ok, err := readLine(r, maxLineBytes)
		if ok {
			n++
			if n >= first && n < first+limit && !full {
				if b.Len()+len(line) > maxTextBytes && last > 0 {
					full = true
				} else {
					text := strings.ToValidUTF8(string(line), "\uFFFD")
					if size > len(line) {
						text += fmt.Sprintf("[… %d more bytes in this line]", size-len(line))
					}
					fmt.Fprintf(&b, "%6d\t%s\n", n, text)
					last = n
				}
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return ToolResult{}, err
		}
	}
	switch {
	case n == 0:
		return ToolResult{Text: path + " is empty"}, nil
	case last == 0:
		return ToolResult{}, fmt.Errorf("%s only has %d lines", path, n)
	}
	head := fmt.Sprintf("%s, lines %d to %d of %d", path, first, last, n)
	if last < n {
		head += fmt.Sprintf(" (offset %d goes on)", last+1)
	}
	return ToolResult{Text: head + "\n" + b.String()}, nil
}

// readLine reads a line, and returns at most keep bytes of it, without its
// newline, and how many it has.  ok is whether there was one.
func readLine(r *bufio.Reader, keep int) (line []byte, size int, ok bool, err error) {
	for {
		part, err := r.ReadSlice('\n')
		ok = ok || len(part) > 0
		part = bytes.TrimSuffix(part, []byte("\n"))
		size += len(part)
		line = append(line, part[:min(len(part), keep-len(line))]...)
		if err != bufio.ErrBufferFull {
			return line, size, ok, err
		}
	}
}

// EditFileTool changes files.
type EditFileTool struct{}

var _ ReviewedTool = EditFileTool{}

type EditFileInput struct {
	Path          string `json:"path" jsonschema:"the file; relative paths are in the current directory, which is the scratch directory"`
	Old           string `json:"old" jsonschema:"exactly what to replace, with its whitespace, but without read_file's line numbers; empty to make a new file"`
	New           string `json:"new" jsonschema:"what to replace it with"`
	ReplaceAll    bool   `json:"replaceAll,omitempty" jsonschema:"replace every match, rather than failing if there's more than one"`
	Hex           bool   `json:"hex,omitempty" jsonschema:"old and new are bytes in hexadecimal, for files that aren't text"`
	Justification string `json:"justification" jsonschema:"one sentence on how this serves the user's request"`
}

const EditFileToolDescription = `Replace text, or bytes, in a file, or make a new file.

It fails if "old" isn't in the file exactly, or is there more than once without replaceAll.  Read the file first, and include enough of the lines around the change for only one match.  To make a new file, leave "old" empty.

The user may be asked to approve it.
`

func (EditFileTool) Describe() *ToolDescription {
	return &ToolDescription{
		Name:        "edit_file",
		Description: EditFileToolDescription,
		InputSchema: schemaFor[EditFileInput](),
	}
}

// edit is a change to a file that can be made.
type edit struct {
	path          string // with symbolic links followed
	create        bool
	before, after []byte
	// at are the offsets of the matches in before.
	at []int
	// old and new are what's replaced.
	old, new []byte
}

// plan works out the change, without making it.
func (EditFileTool) plan(env ToolEnv, in EditFileInput) (*edit, error) {
	path, err := env.path(in.Path)
	if err != nil {
		return nil, err
	}
	e := &edit{path: path, old: []byte(in.Old), new: []byte(in.New)}
	if in.Hex {
		for _, b := range []*[]byte{&e.old, &e.new} {
			if *b, err = hex.DecodeString(strings.Join(strings.Fields(string(*b)), "")); err != nil {
				return nil, fmt.Errorf("with hex, old and new have to be hexadecimal: %w", err)
			}
		}
	}
	if bytes.Equal(e.old, e.new) {
		return nil, errors.New("old and new are the same")
	}

	// Write to what a link points to, and show that it's there.
	real, err := filepath.EvalSymlinks(path)
	if errors.Is(err, fs.ErrNotExist) {
		if len(e.old) > 0 {
			return nil, fmt.Errorf("%s doesn't exist", path)
		}
		if _, err := os.Lstat(path); err == nil {
			return nil, fmt.Errorf("%s is a link to something that doesn't exist", path)
		}
		e.create, e.after = true, e.new
		e.path, err = evalParents(path)
		return e, err
	}
	if err != nil {
		return nil, err
	}
	e.path = real
	st, err := os.Stat(real)
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%s isn't a regular file", path)
	}
	if e.before, err = os.ReadFile(real); err != nil {
		return nil, err
	}
	if len(e.old) == 0 {
		if len(e.before) > 0 {
			return nil, fmt.Errorf("%s exists already, so old can't be empty", path)
		}
		e.after = e.new
		return e, nil
	}
	for i := 0; ; {
		j := bytes.Index(e.before[i:], e.old)
		if j < 0 {
			break
		}
		e.at = append(e.at, i+j)
		i += j + len(e.old)
	}
	switch {
	case len(e.at) == 0:
		return nil, e.noMatch(path)
	case len(e.at) > 1 && !in.ReplaceAll:
		return nil, fmt.Errorf("old is in %s %d times, at lines %s; include more of the lines around the one to change, or use replaceAll", path, len(e.at), e.lines())
	}
	e.after = bytes.ReplaceAll(e.before, e.old, e.new)
	return e, nil
}

// evalParents follows the links in the path of a file that doesn't exist.
func evalParents(path string) (string, error) {
	dir := filepath.Dir(path)
	if dir == path {
		return path, nil
	}
	real, err := filepath.EvalSymlinks(dir)
	if errors.Is(err, fs.ErrNotExist) {
		real, err = evalParents(dir)
	}
	return filepath.Join(real, filepath.Base(path)), err
}

// lines lists the lines that the matches are at.
func (e *edit) lines() string {
	var ns []string
	for i, at := range e.at {
		if i == 10 {
			ns = append(ns, "…")
			break
		}
		ns = append(ns, fmt.Sprint(1+bytes.Count(e.before[:at], []byte("\n"))))
	}
	return strings.Join(ns, ", ")
}

// noMatch explains that there's no match, and why that might be.
func (e *edit) noMatch(path string) error {
	err := fmt.Errorf("old isn't in %s exactly as given", path)
	trim := func(b []byte) []string {
		lines := strings.Split(strings.Trim(string(b), "\r\n"), "\n")
		for i := range lines {
			lines[i] = strings.TrimSpace(lines[i])
		}
		return lines
	}
	old, lines := trim(e.old), strings.Split(string(e.before), "\n")
	for i := range lines {
		lines[i] = strings.TrimSpace(lines[i])
	}
	for i := 0; i+len(old) <= len(lines); i++ {
		if strings.Join(lines[i:i+len(old)], "\n") == strings.Join(old, "\n") {
			return fmt.Errorf("%w, but line %d on is the same except for whitespace", err, i+1)
		}
	}
	return err
}

func (t EditFileTool) Review(env ToolEnv, input []byte) (Action, error) {
	in, err := parseInput[EditFileInput](input)
	if err != nil {
		return Action{}, err
	}
	e, err := t.plan(env, in)
	if err != nil {
		return Action{}, err
	}
	a := Action{Justification: in.Justification}
	if !utf8.Valid(e.before) || !utf8.Valid(e.after) {
		a.Detail = fmt.Sprintf("In %s, which isn't text, at byte offsets %v, replace\n%s\nwith\n%s", e.path, e.at, hex.Dump(e.old), hex.Dump(e.new))
		return a, nil
	}
	from := e.path
	if e.create {
		from = "/dev/null"
	}
	a.Detail = udiff.Unified(from, e.path, string(e.before), string(e.after))
	if e.create && len(e.after) == 0 {
		a.Detail = "Make the empty file " + e.path
	}
	return a, nil
}

func (t EditFileTool) Call(ctx context.Context, env ToolEnv, input []byte) (ToolResult, error) {
	in, err := parseInput[EditFileInput](input)
	if err != nil {
		return ToolResult{}, err
	}
	// Again, since the file may have changed since it was reviewed.
	e, err := t.plan(env, in)
	if err != nil {
		return ToolResult{}, err
	}
	if e.create {
		if err := os.MkdirAll(filepath.Dir(e.path), 0o755); err != nil {
			return ToolResult{}, err
		}
		f, err := os.OpenFile(e.path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if err != nil {
			return ToolResult{}, err
		}
		_, err = f.Write(e.after)
		if err := errors.Join(err, f.Close()); err != nil {
			return ToolResult{}, err
		}
		return ToolResult{Text: "Made " + e.path}, nil
	}
	if err := replaceFile(e.path, e.after); err != nil {
		return ToolResult{}, err
	}
	if len(e.at) == 0 {
		return ToolResult{Text: "Wrote " + e.path}, nil
	}
	return ToolResult{Text: fmt.Sprintf("Replaced %d match(es) in %s, at line(s) %s", len(e.at), e.path, e.lines())}, nil
}

// replaceFile replaces the contents of a file all at once, keeping its mode.
func replaceFile(path string, data []byte) error {
	st, err := os.Stat(path)
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".coxswain-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name()) // if it isn't renamed
	_, err = f.Write(data)
	if err := errors.Join(err, f.Chmod(st.Mode().Perm()), f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
