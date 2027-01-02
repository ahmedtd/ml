package main

import (
	"path/filepath"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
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

// tuiKeys gives m key presses: text, or the names of special keys.
func tuiKeys(t *testing.T, m Model, keys ...string) Model {
	t.Helper()
	special := map[string]tea.KeyPressMsg{
		"enter":  {Code: tea.KeyEnter},
		"esc":    {Code: tea.KeyEscape},
		"tab":    {Code: tea.KeyTab},
		"up":     {Code: tea.KeyUp},
		"down":   {Code: tea.KeyDown},
		"pgup":   {Code: tea.KeyPgUp},
		"pgdown": {Code: tea.KeyPgDown},
		"ctrl+n": {Code: 'n', Mod: tea.ModCtrl},
		"ctrl+o": {Code: 'o', Mod: tea.ModCtrl},
		"ctrl+y": {Code: 'y', Mod: tea.ModCtrl},
		"ctrl+x": {Code: 'x', Mod: tea.ModCtrl},
	}
	for _, k := range keys {
		msgs := []tea.KeyPressMsg{special[k]}
		if special[k].Code == 0 {
			msgs = nil
			for _, r := range k {
				msgs = append(msgs, tea.KeyPressMsg{Code: r, Text: string(r)})
			}
		}
		for _, msg := range msgs {
			next, _ := m.Update(msg)
			m = next.(Model)
		}
	}
	return m
}

func TestTUIConversations(t *testing.T) {
	chatter := &scriptedChatter{replies: []llm.Message{{Role: llm.Assistant, Content: "One."}, {Role: llm.Assistant, Content: "Two."}}}
	s := testSessions(t, &fakeModels{chatter: chatter, tools: []Tool{echoTool{}}}, filepath.Join(t.TempDir(), "db"))
	m := newModel(s, nil)
	next, _ := m.Update(tea.WindowSizeMsg{Width: 100, Height: 30})
	m = next.(Model)
	view := func() string {
		t.Helper()
		next, _ := m.Update(refreshMsg{})
		m = next.(Model)
		v := ansi.Strip(m.View().Content)
		if lines := strings.Split(v, "\n"); len(lines) != 30 {
			t.Errorf("%d lines, want 30:\n%s", len(lines), v)
		}
		for line := range strings.Lines(v) {
			if w := lipgloss.Width(strings.TrimSuffix(line, "\n")); w > 100 {
				t.Errorf("line is %d wide: %q", w, line)
			}
		}
		return v
	}
	has := func(v string, wants ...string) {
		t.Helper()
		for _, want := range wants {
			if !strings.Contains(v, want) {
				t.Errorf("view doesn't have %q:\n%s", want, v)
			}
		}
	}
	has(view(), "Conversations", "▸New conversation", "system> You are Coxswain", "ctrl+o edits it", "tools> httprequest (if the model can call them)", "local hf:org/default")

	// Edit the system prompt, then send a message.
	m = tuiKeys(t, m, "ctrl+o", "Also, rhyme.")
	has(view(), "esc when done", "Also, rhyme.")
	m = tuiKeys(t, m, "esc", "first message", "enter")
	first := m.convo
	waitIdle(t, first, 2)
	has(view(), "▸first message", "user> first message", "assistant> One.", "ctrl+o shows it")
	if got := chatter.requests[0].Messages[0].Content; !strings.HasSuffix(got, "Also, rhyme.") {
		t.Errorf("system prompt %q", got)
	}
	// It can only be read now.
	m = tuiKeys(t, m, "ctrl+o", "x")
	v := view()
	has(v, "system> You are Coxswain", "> x")
	if strings.Contains(v, "One.") {
		t.Errorf("the top isn't shown:\n%s", v)
	}
	// Scroll down to the end.
	for range 10 {
		v += view()
		m = tuiKeys(t, m, "pgdown")
	}
	has(v, "The current directory is", "Make an HTTP request.", `"textBody"`)
	has(view(), "assistant> One.")
	m = tuiKeys(t, m, "pgup")
	if v := view(); strings.Contains(v, "One.") {
		t.Errorf("page up didn't scroll:\n%s", v)
	}
	m = tuiKeys(t, m, "ctrl+o")
	has(view(), "tools> httprequest  ", "assistant> One.", "> x")

	// Another conversation, and back to the first, with its draft.
	m = tuiKeys(t, m, "ctrl+n")
	if v := view(); strings.Contains(v, "One.") || strings.Contains(v, "> x") {
		t.Errorf("the new conversation shows the first one's:\n%s", v)
	}
	m = tuiKeys(t, m, "second", "enter")
	waitIdle(t, m.convo, 2)
	has(view(), "▸second", " first message", "Two.")
	m = tuiKeys(t, m, "tab", "down")
	if m.convo != first {
		t.Error("down in the list didn't go to the first conversation")
	}
	has(view(), "▸first message", "One.", "> x")
	m = tuiKeys(t, m, "up", "up", "enter")
	if m.convo == first || m.focus != focusInput {
		t.Error("up in the list didn't go to the second conversation, or enter to the input")
	}

	// Narrow, the list takes the conversation's place.
	next, _ = m.Update(tea.WindowSizeMsg{Width: 50, Height: 30})
	m = next.(Model)
	if v := view(); strings.Contains(v, "Conversations") {
		t.Errorf("narrow view has the list:\n%s", v)
	}
	m = tuiKeys(t, m, "tab")
	has(view(), "Conversations", "▸second")
}

func TestTUIModel(t *testing.T) {
	s := testSessions(t, &fakeModels{}, filepath.Join(t.TempDir(), "db"))
	m := newModel(s, nil)
	next, _ := m.Update(tea.WindowSizeMsg{Width: 100, Height: 30})
	m = next.(Model)
	run := func(command string) string {
		t.Helper()
		if cmd := m.command(command); cmd != nil {
			next, _ := m.Update(cmd())
			m = next.(Model)
		}
		next, _ := m.Update(refreshMsg{})
		m = next.(Model)
		return ansi.Strip(m.View().Content)
	}
	if v := run("/model"); !strings.Contains(v, "local hf:org/small") || !strings.Contains(v, "local hf:org/big") {
		t.Errorf("/model shows\n%s", v)
	}
	if v := run("/model hf:org/big"); !strings.Contains(v, "the model is now local hf:org/big") || m.convo.Snapshot().Model != (ModelRef{backendLocal, "hf:org/big"}) {
		t.Errorf("/model hf:org/big shows\n%s", v)
	}
	if v := run("/model local missing"); !strings.Contains(v, "no such model") || m.convo.Snapshot().Model.Model != "hf:org/big" {
		t.Errorf("/model local missing shows\n%s", v)
	}
}
