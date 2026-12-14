package main

import (
	"path/filepath"
	"strings"
	"testing"

	"charm.land/lipgloss/v2"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/charmbracelet/x/ansi"
	"github.com/charmbracelet/x/ansi/kitty"
)

func TestMessageCardView(t *testing.T) {
	cards := makeMessageCards([]llm.Message{
		{Role: llm.Assistant, Thinking: "Hmm.", Content: "Fetching.", ToolCalls: []llm.ToolCall{{Name: "get", Arguments: []byte(`{"url":"u"}`)}}},
		{Role: llm.Tool, ToolName: "get", Content: strings.Repeat("line\n", 20)},
	}, nil)
	got := ansi.Strip(cards[0].View(80))
	for _, want := range []string{"assistant> ", "Hmm.", "Fetching.", `→ get {"url":"u"}`} {
		if !strings.Contains(got, want) {
			t.Errorf("assistant card %q doesn't contain %q", got, want)
		}
	}
	got = ansi.Strip(cards[1].View(80))
	if !strings.HasPrefix(got, "tool[get]> line") || !strings.Contains(got, "(12 more lines)") || strings.Count(got, "line ") != maxToolLines {
		t.Errorf("tool card:\n%s", got)
	}
}

func TestImages(t *testing.T) {
	a, err := readAttachment(` "file://` + shapes + `" `)
	if err != nil {
		t.Fatal(err)
	}
	if got := a.String(); got != "shapes.png (1000×700)" {
		t.Errorf("attachment %q", got)
	}
	if _, err := readAttachment("tui.go"); err == nil {
		t.Error("tui.go is an image")
	}

	// Without graphics, an image is its size.
	msgs := []llm.Message{{Role: llm.User, Content: "what's this?", Images: []llm.Image{a.data}}}
	got := ansi.Strip(makeMessageCards(msgs, nil)[0].View(80))
	if want := "user> [png image, 1000×700]\n      what's this?"; strings.TrimRight(got, " \n") != want {
		t.Errorf("card %q, want %q", got, want)
	}

	// With them, it's sent once, then placeholders: 40 columns, and rows
	// for its aspect with cells twice as tall as wide.
	g := &graphics{images: map[[32]byte]kittyImage{}}
	seq, err := g.send(a.data, 74)
	if err != nil {
		t.Fatal(err)
	}
	opts, _, _ := strings.Cut(strings.TrimPrefix(seq, "\x1b_G"), ";")
	if want := "f=100,q=2,i=1,U=1,c=40,r=14,a=T,m=1"; opts != want {
		t.Errorf("sequence's options are %q, want %q", opts, want)
	}
	if seq, _ := g.send(a.data, 74); seq != "" {
		t.Error("image sent twice")
	}
	view := makeMessageCards(msgs, g)[0].View(80)
	lines := strings.Split(strings.TrimSuffix(view, "\n"), "\n")
	if len(lines) != 15 {
		t.Fatalf("%d lines, want 14 of image and 1 of text:\n%s", len(lines), view)
	}
	for i, line := range lines[:14] {
		line = ansi.Strip(line)
		if n := strings.Count(line, string(kitty.Placeholder)); n != 40 {
			t.Errorf("line %d has %d placeholders, want 40", i, n)
		}
		if !strings.ContainsRune(line, kitty.Diacritic(i)) {
			t.Errorf("line %d doesn't say it's row %d", i, i)
		}
	}
	if w := lipgloss.Width(lines[0]); w != 46 {
		t.Errorf("first line is %d wide, want 46", w)
	}
}

var shapes, _ = filepath.Abs("../../models/gemma4/testdata/shapes.png")
