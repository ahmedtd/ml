package llm

import (
	"context"
	"strings"
	"testing"
	"time"
)

// multiModel is a fakeModel with other contexts, which it counts.
type multiModel struct {
	fakeModel
	open, made int
	all        []*fakeContext
}

type fakeContext struct {
	fakeModel
	of     *multiModel
	closed bool
}

func (m *multiModel) NewContext() Context {
	c := &fakeContext{fakeModel: fakeModel{reply: m.reply, max: m.max}, of: m}
	m.open++
	m.made++
	m.all = append(m.all, c)
	return c
}

func (c *fakeContext) Close() {
	if c.closed {
		panic("closed twice")
	}
	c.closed = true
	c.of.open--
}

func TestChatModelContexts(t *testing.T) {
	m := &multiModel{fakeModel: fakeModel{reply: append(byteTokenizer{}.Encode("fine"), tokStop), max: 10000}}
	c := NewChatModel(m, fakeFormat)
	c.SetMaxContexts(3)
	chats := map[string][]Message{}
	// ask adds to a chat, and returns how many tokens were run for it, but
	// for the reply.
	ask := func(chat, text string) int {
		t.Helper()
		chats[chat] = append(chats[chat], Message{Role: User, Content: text})
		resp, err := c.Chat(context.Background(), &ChatRequest{Messages: chats[chat]}, nil)
		if err != nil {
			t.Fatal(err)
		}
		chats[chat] = append(chats[chat], resp.Message)
		return resp.PromptEvaluated
	}
	few := func(name string, got int) {
		t.Helper()
		if got > 60 {
			t.Errorf("%s ran %d tokens", name, got)
		}
	}
	long := func(s string) string { return "the same start " + strings.Repeat(s, 500) }

	ask("a", long("a"))
	ask("b", long("b"))
	few("going on with a", ask("a", "more"))
	few("going on with b", ask("b", "more"))
	if m.made != 2 || m.appended != 0 {
		t.Errorf("made %d contexts, want 2; %d tokens in the model's own", m.made, m.appended)
	}
	// Short chats with the same start, such as reviews, share a context
	// rather than taking the others'.
	for _, s := range []string{"r1", "r2", "r3", "r4"} {
		ask(s, strings.Repeat("review this ", 10)+s)
	}
	few("a, after reviews", ask("a", "and more"))
	few("b, after reviews", ask("b", "and more"))
	if m.made != 3 || m.open != 3 {
		t.Errorf("made %d contexts, with %d open, want 3", m.made, m.open)
	}
	// Another long one takes the place of the one used longest ago, the
	// reviews'.
	ask("d", long("d"))
	few("a, after d", ask("a", "x"))
	few("b, after d", ask("b", "x"))
	few("d", ask("d", "x"))
	if m.open != 3 {
		t.Errorf("%d contexts are open, want 3", m.open)
	}

	// Idle ones are freed.
	if n := c.FreeIdle(time.Now().Add(-time.Hour)); n != 0 {
		t.Errorf("freed %d that aren't idle", n)
	}
	time.Sleep(2 * time.Millisecond)
	since := time.Now()
	ask("b", "x")
	if n := c.FreeIdle(since); n != 2 || m.open != 1 {
		t.Errorf("freed %d, leaving %d, want 2 and 1", n, m.open)
	}
	few("b, which wasn't idle", ask("b", "x"))
	if n := ask("a", "x"); n < 500 {
		t.Errorf("a only ran %d tokens, though it was freed", n)
	}
	c.SetMaxContexts(1)
	if m.open != 1 {
		t.Errorf("%d contexts are open, want 1", m.open)
	}
	c.Reset()
	if m.open != 0 {
		t.Errorf("after Reset, %d contexts are open", m.open)
	}
}

// TestChatModelOneContext checks that a model without others still works.
func TestChatModelOneContext(t *testing.T) {
	m := &fakeModel{reply: append(byteTokenizer{}.Encode("fine"), tokStop), max: 1000}
	c := NewChatModel(m, fakeFormat)
	c.SetMaxContexts(3)
	for _, text := range []string{"one", "two", "one"} {
		if _, err := c.Chat(context.Background(), &ChatRequest{Messages: []Message{{Role: User, Content: text}}}, nil); err != nil {
			t.Fatal(err)
		}
	}
	if n := c.FreeIdle(time.Now().Add(time.Hour)); n != 1 || m.Len() != 0 {
		t.Errorf("freed %d, leaving %d tokens", n, m.Len())
	}
	if _, err := c.Chat(context.Background(), &ChatRequest{Messages: []Message{{Role: User, Content: "again"}}}, nil); err != nil {
		t.Fatal(err)
	}
}
