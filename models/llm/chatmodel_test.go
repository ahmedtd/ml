package llm

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

// Tokens of the fake format: bytes are themselves, and these are special.
const (
	tokStop = 256 + iota
	tokThinkStart
	tokThinkEnd
	tokReply // where the reply starts in a prompt
)

var specials = map[string]int{"<stop>": tokStop, "<think>": tokThinkStart, "</think>": tokThinkEnd, "<reply>": tokReply}

type byteTokenizer struct{}

func (byteTokenizer) Encode(text string) []int {
	var ids []int
	for text != "" {
		special := false
		for s, id := range specials {
			if rest, ok := strings.CutPrefix(text, s); ok {
				ids, text, special = append(ids, id), rest, true
				break
			}
		}
		if !special {
			ids, text = append(ids, int(text[0])), text[1:]
		}
	}
	return ids
}

func (byteTokenizer) Decode(tokens []int) []byte {
	var out []byte
	for _, id := range tokens {
		if id < 256 {
			out = append(out, byte(id))
			continue
		}
		for s, sid := range specials {
			if sid == id {
				out = append(out, s...)
			}
		}
	}
	return out
}

func renderFake(msgs []Message, think bool) (string, error) {
	var b strings.Builder
	for _, m := range msgs {
		b.WriteString(string(m.Role) + ":" + m.Content + "\n")
	}
	if !think {
		b.WriteString("<think></think>")
	}
	b.WriteString("<reply>")
	return b.String(), nil
}

var fakeFormat = Format{
	Tokenizer:   byteTokenizer{},
	Render:      renderFake,
	Stop:        []int{tokStop},
	ThinkStart:  tokThinkStart,
	ThinkEnd:    tokThinkEnd,
	ThinkHeader: "hdr\n",
}

// fakeModel replies with reply (then tokStop) after the last tokReply in its
// context, whatever came before.
type fakeModel struct {
	context  []int
	reply    []int
	max      int
	appended int // tokens run through the model
}

func (m *fakeModel) Append(tokens []int) ([]float32, error) {
	if len(m.context)+len(tokens) > m.max {
		return nil, errors.New("too many tokens")
	}
	m.context = append(m.context, tokens...)
	m.appended += len(tokens)
	k := len(m.context)
	for k > 0 && m.context[k-1] != tokReply {
		k--
	}
	k = len(m.context) - k
	next := tokStop
	if k < len(m.reply) {
		next = m.reply[k]
	}
	logits := make([]float32, 260)
	logits[next] = 1
	return logits, nil
}

func (m *fakeModel) Truncate(n int)  { m.context = m.context[:n] }
func (m *fakeModel) Len() int        { return len(m.context) }
func (m *fakeModel) MaxContext() int { return m.max }

// collect runs a request, gathering its deltas.
func collect(t *testing.T, c *ChatModel, req *ChatRequest) (*ChatResponse, []Delta) {
	t.Helper()
	updates := make(chan Delta)
	var deltas []Delta
	done := make(chan struct{})
	go func() {
		for d := range updates {
			deltas = append(deltas, d)
		}
		close(done)
	}()
	resp, err := c.Chat(context.Background(), req, updates)
	<-done
	if err != nil {
		t.Fatal(err)
	}
	return resp, deltas
}

func TestChatModelThinking(t *testing.T) {
	// "é" is two tokens, which mustn't be sent apart.
	reply := slices.Concat([]int{tokThinkStart}, fakeFormat.Tokenizer.Encode("hdr\n  Let me see. \n"),
		[]int{tokThinkEnd}, fakeFormat.Tokenizer.Encode("\n\nCafé time.  \n"))
	m := &fakeModel{reply: reply, max: 1000}
	c := NewChatModel(m, fakeFormat)
	resp, deltas := collect(t, c, &ChatRequest{Messages: []Message{{Role: User, Content: "hi"}}, Think: true})

	var thinking, content strings.Builder
	for _, d := range deltas {
		if (d.Thinking == "") == (d.Content == "") {
			t.Errorf("delta %+v isn't one of thinking or content", d)
		}
		if !utf8.ValidString(d.Thinking + d.Content) {
			t.Errorf("delta %+v isn't valid UTF-8", d)
		}
		thinking.WriteString(d.Thinking)
		content.WriteString(d.Content)
	}
	want := Message{Role: Assistant, Thinking: "Let me see.", Content: "Café time."}
	if resp.Message != want {
		t.Errorf("message %+v, want %+v", resp.Message, want)
	}
	if thinking.String() != want.Thinking || content.String() != want.Content {
		t.Errorf("deltas add up to %q, %q; want %q, %q", thinking.String(), content.String(), want.Thinking, want.Content)
	}
	if resp.DoneReason != DoneStop || resp.ReplyTokens != len(reply) {
		t.Errorf("done %q after %d tokens, want %q after %d", resp.DoneReason, resp.ReplyTokens, DoneStop, len(reply))
	}
}

func TestChatModelReusesContext(t *testing.T) {
	reply := fakeFormat.Tokenizer.Encode("Hello!")
	m := &fakeModel{reply: reply, max: 1000}
	c := NewChatModel(m, fakeFormat)
	msgs := []Message{{Role: System, Content: "be nice"}, {Role: User, Content: "hi"}}
	resp, _ := collect(t, c, &ChatRequest{Messages: msgs})
	if resp.PromptEvaluated != resp.PromptTokens {
		t.Errorf("first request evaluated %d of %d prompt tokens", resp.PromptEvaluated, resp.PromptTokens)
	}

	// The next chat has the first in common up to the reply, which is
	// written differently in the chat than it was generated.
	first, _ := renderFake(msgs, false)
	common := len(fakeFormat.Tokenizer.Encode(strings.TrimSuffix(first, "<think></think><reply>")))
	msgs = append(msgs, resp.Message, Message{Role: User, Content: "bye"})
	m.appended = 0
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if want := resp.PromptTokens - common; resp.PromptEvaluated != want {
		t.Errorf("second request evaluated %d of %d prompt tokens, want %d", resp.PromptEvaluated, resp.PromptTokens, want)
	}
	if want := resp.PromptEvaluated + resp.ReplyTokens; m.appended != want {
		t.Errorf("model ran %d tokens, want %d", m.appended, want)
	}

	// The same chat again runs only its last token.
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if resp.PromptEvaluated != 1 {
		t.Errorf("repeated request evaluated %d prompt tokens, want 1", resp.PromptEvaluated)
	}
	if resp.Message.Content != "Hello!" {
		t.Errorf("reply %q", resp.Message.Content)
	}
}

func TestChatModelLimits(t *testing.T) {
	msgs := []Message{{Role: User, Content: "hi"}}
	prompt, _ := renderFake(msgs, false)
	n := len(fakeFormat.Tokenizer.Encode(prompt))
	reply := fakeFormat.Tokenizer.Encode("a long reply")

	c := NewChatModel(&fakeModel{reply: reply, max: 1000}, fakeFormat)
	resp, _ := collect(t, c, &ChatRequest{Messages: msgs, MaxTokens: 3})
	if resp.DoneReason != DoneLength || resp.Message.Content != "a l" {
		t.Errorf("with MaxTokens 3: %q, %q", resp.DoneReason, resp.Message.Content)
	}

	c = NewChatModel(&fakeModel{reply: reply, max: n + 2}, fakeFormat)
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if resp.DoneReason != DoneContext || resp.Message.Content != "a l" {
		t.Errorf("with room for 2 more tokens: %q, %q", resp.DoneReason, resp.Message.Content)
	}

	c = NewChatModel(&fakeModel{reply: reply, max: n - 1}, fakeFormat)
	if _, err := c.Chat(context.Background(), &ChatRequest{Messages: msgs}, nil); !errors.Is(err, ErrContextFull) {
		t.Errorf("with too long a prompt: %v, want ErrContextFull", err)
	}
}

func TestChatModelCancel(t *testing.T) {
	m := &fakeModel{reply: fakeFormat.Tokenizer.Encode("never read"), max: 1000}
	c := NewChatModel(m, fakeFormat)
	ctx, cancel := context.WithCancel(context.Background())
	updates := make(chan Delta)
	errs := make(chan error)
	go func() {
		_, err := c.Chat(ctx, &ChatRequest{Messages: []Message{{Role: User, Content: "hi"}}}, updates)
		errs <- err
	}()
	if d := <-updates; d.Content != "n" {
		t.Errorf("first delta %+v", d)
	}
	cancel()
	if err := <-errs; !errors.Is(err, context.Canceled) {
		t.Errorf("Chat returned %v, want context.Canceled", err)
	}
	if _, ok := <-updates; ok {
		t.Error("updates wasn't closed")
	}
}
