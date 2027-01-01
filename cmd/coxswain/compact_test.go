package main

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/charmbracelet/x/ansi"
)

// bigTool returns 4000 bytes, about 1000 tokens, that start with its input.
type bigTool struct{ echoTool }

func (bigTool) Call(ctx context.Context, env ToolEnv, in []byte) (ToolResult, error) {
	return ToolResult{Text: fmt.Sprintf("%-4000s", in)}, nil
}

func bigCall(i int) llm.Message {
	return llm.Message{Role: llm.Assistant, Thinking: fmt.Sprintf("thought %d", i), ToolCalls: []llm.ToolCall{
		{ID: fmt.Sprintf("c%d", i), Name: "httprequest", Arguments: fmt.Appendf(nil, `{"url":"page%d"}`, i)},
	}}
}

func summary(text string) llm.Message { return llm.Message{Role: llm.Assistant, Content: text} }

// estimate is a count of tokens like the real ones, for scriptedChatter.
func estimate(req *llm.ChatRequest) int { return estimateMessages(req.Messages) }

func all(msgs []llm.Message) string {
	var b strings.Builder
	for _, m := range msgs {
		fmt.Fprintf(&b, "%s: %s %s\n", m.Role, m.Thinking, m.Content)
	}
	return b.String()
}

func TestCompactDuringTurn(t *testing.T) {
	chatter := &scriptedChatter{tokens: estimate, summaries: []llm.Message{summary("## Goal\nFirst <|summary."), summary("Second summary.")}}
	for i := range 12 {
		chatter.replies = append(chatter.replies, bigCall(i))
	}
	chatter.replies = append(chatter.replies, llm.Message{Role: llm.Assistant, Content: "Done."})
	path := filepath.Join(t.TempDir(), "db")
	s := testSessions(t, &fakeModels{chatter: chatter, tools: []Tool{bigTool{}}, max: 20000, compactAt: 6000}, path)
	c := s.New()
	if err := s.Send(c, "Look at the pages, but don't touch page7."); err != nil {
		t.Fatal(err)
	}
	snap := waitIdle(t, c, 26)
	if len(snap.Compactions) != 2 || snap.Err != nil || snap.CompactErr != nil {
		t.Fatalf("compactions %+v, errors %v, %v", snap.Compactions, snap.Err, snap.CompactErr)
	}
	for i, req := range chatter.requests {
		if n := estimate(req); n > 7500 {
			t.Errorf("request %d has %d tokens", i, n)
		}
		// The user's words are always there, and results follow their calls.
		if !strings.Contains(all(req.Messages), "don't touch page7") {
			t.Errorf("request %d has lost the user's message", i)
		}
		for j, m := range req.Messages {
			if m.Role == llm.Tool && (req.Messages[j-1].Role != llm.Assistant || req.Messages[j-1].ToolCalls[0].ID != m.ToolCallID) {
				t.Errorf("request %d: message %d is a result without its call", i, j)
			}
		}
		if last := req.Messages[len(req.Messages)-1]; i > 0 && !strings.Contains(last.Content, fmt.Sprintf("page%d", i-1)) {
			t.Errorf("request %d ends with %.40q", i, last.Content)
		}
	}
	// The model is asked in the same context, so as not to run it again.
	sum := chatter.summaryRequests[0]
	before := chatter.requests[0]
	if !reflect.DeepEqual(sum.Tools, before.Tools) || sum.Think != before.Think || sum.Messages[0].Content != before.Messages[0].Content {
		t.Error("the request for a summary has another start")
	}
	last := sum.Messages[len(sum.Messages)-1]
	if prev := sum.Messages[len(sum.Messages)-2]; last.Role != llm.User || last.Content != compactPrompt || prev.Role != llm.Tool {
		t.Errorf("the request for a summary ends with %s, %s: %.40q", prev.Role, last.Role, last.Content)
	}
	if sum.MaxTokens != maxSummaryTokens {
		t.Errorf("at most %d tokens", sum.MaxTokens)
	}
	// The second replaces the first, which it's made from.
	if text := all(chatter.summaryRequests[1].Messages); !strings.Contains(text, "First < |summary.") {
		t.Errorf("the second request for a summary doesn't have the first:\n%.3000s", text)
	}
	if text := all(chatter.requests[12].Messages); !strings.Contains(text, "Second summary.") || strings.Contains(text, "First") {
		t.Errorf("the last request has\n%.3000s", text)
	}
	// Nothing is gone for the user, or from what's saved.
	if got := snap.Messages[2].Content; len(got) != 4000 {
		t.Errorf("the first result has %d bytes", len(got))
	}
	s.Close()
	s = testSessions(t, &fakeModels{chatter: chatter}, path)
	c2, err := s.Get(c.id)
	if err != nil {
		t.Fatal(err)
	}
	again := c2.Snapshot()
	if !reflect.DeepEqual(again.Messages, snap.Messages) || len(again.Compactions) != 2 || again.Compactions[1].Summary != "Second summary." ||
		again.Compactions[1].Until != snap.Compactions[1].Until {
		t.Errorf("saved %+v", again.Compactions)
	}
	if again.Context.Tokens != snap.Context.Tokens || again.Context.Max != 20000 {
		t.Errorf("context %+v, want %+v", again.Context, snap.Context)
	}
}

// longChat returns a conversation with n rounds of a question and a long answer.
func longChat(t *testing.T, models *fakeModels, n int) (*Sessions, *Conversation) {
	t.Helper()
	s := testSessions(t, models, filepath.Join(t.TempDir(), "db"))
	c := s.New()
	for i := range n {
		c.messageHistory = append(c.messageHistory,
			llm.Message{Role: llm.User, Content: fmt.Sprintf("question %d", i)},
			llm.Message{Role: llm.Assistant, Content: fmt.Sprintf("answer %d %s", i, strings.Repeat("word ", 800))})
	}
	return s, c
}

func TestCompactAsked(t *testing.T) {
	chatter := &scriptedChatter{tokens: estimate, summaries: []llm.Message{bigCall(0), summary("In short.")},
		replies: []llm.Message{{Role: llm.Assistant, Content: "Yes."}}}
	s, c := longChat(t, &fakeModels{chatter: chatter}, 5)
	if err := s.Compact(c, " the numbers "); err != nil {
		t.Fatal(err)
	}
	snap := waitFor(t, c, "the compaction", func(s Snapshot) bool { return !s.Pumping && len(s.Compactions) == 1 })
	k := snap.Compactions[0]
	if snap.Err != nil || snap.CompactErr != nil || len(snap.Messages) != 10 || 2*k.Before < 3*k.After || !snap.Context.Estimated || snap.Context.Tokens != k.After {
		t.Errorf("state %+v, compaction %+v", snap.Context, k)
	}
	// It called a tool the first time, which wasn't done.
	if len(chatter.summaryRequests) != 2 || len(chatter.requests) != 0 {
		t.Errorf("%d requests for a summary, and %d others", len(chatter.summaryRequests), len(chatter.requests))
	}
	sum := chatter.summaryRequests[0].Messages
	if last := sum[len(sum)-1]; last.Role != llm.User || !strings.HasSuffix(last.Content, "focuses on this: the numbers") {
		t.Errorf("request for a summary ends with %+v", last)
	}
	if err := s.Send(c, "And?"); err != nil {
		t.Fatal(err)
	}
	waitIdle(t, c, 12)
	got := chatter.requests[0].Messages
	if got[1].Role != llm.User || !strings.Contains(got[1].Content, "question 0\n") || !strings.Contains(got[1].Content, "In short.") || strings.Count(got[1].Content, "some of this is left out") != 4 {
		t.Errorf("compacted: %+v", got[1])
	}
	if got[len(got)-1].Content != "And?" || got[len(got)-2].Role != llm.Assistant {
		t.Errorf("request ends with %+v", got[len(got)-2:])
	}

	// There's nothing more to do.
	_, short := longChat(t, &fakeModels{chatter: chatter}, 1)
	short.askCompact("")
	short.Pump(context.Background())
	if snap := short.Snapshot(); snap.CompactErr == nil || snap.Err != nil || len(snap.Compactions) != 0 {
		t.Errorf("a short one: %+v", snap)
	}
}

// fullChatter refuses prompts that are too long, as ChatModel does.
type fullChatter struct {
	scriptedChatter
	max int
}

func (f *fullChatter) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	if estimate(req) > f.max {
		close(updates)
		return nil, llm.ErrContextFull
	}
	return f.scriptedChatter.Chat(ctx, req, updates)
}

func TestCompactFailures(t *testing.T) {
	// Without a summary, it goes on, and doesn't try again at once.
	chatter := &scriptedChatter{tokens: estimate, replies: []llm.Message{{Role: llm.Assistant, Content: "One."}, {Role: llm.Assistant, Content: "Two."}}}
	s, c := longChat(t, &fakeModels{chatter: chatter, compactAt: 4000}, 6)
	s.Send(c, "one")
	snap := waitIdle(t, c, 14)
	if snap.Err != nil || snap.CompactErr == nil || snap.Messages[13].Content != "One." || len(chatter.summaryRequests) != 1 {
		t.Errorf("error %v, compaction error %v, %d requests for a summary", snap.Err, snap.CompactErr, len(chatter.summaryRequests))
	}
	if got := estimate(chatter.requests[0]); got < 6000 {
		t.Errorf("the request has %d tokens", got)
	}

	// One that doesn't fit, though it wasn't expected, is compacted once.
	full := &fullChatter{max: 5000}
	full.summaries = []llm.Message{summary("Short.")}
	full.replies = []llm.Message{{Role: llm.Assistant, Content: "Fits."}}
	s, c = longChat(t, &fakeModels{chatter: full}, 6)
	s.Send(c, "one")
	// The summary's own prompt doesn't fit either with max, so let that in.
	snap = waitFor(t, c, "the reply", func(s Snapshot) bool { return !s.Pumping && (s.Err != nil || len(s.Messages) == 14) })
	if !errors.Is(snap.Err, llm.ErrContextFull) || snap.CompactErr == nil {
		t.Errorf("errors %v, %v", snap.Err, snap.CompactErr)
	}
	full = &fullChatter{max: 7800}
	full.summaries = []llm.Message{summary("Short.")}
	full.replies = []llm.Message{{Role: llm.Assistant, Content: "Fits."}}
	s, c = longChat(t, &fakeModels{chatter: full}, 5)
	s.Send(c, strings.Repeat("long ", 1000))
	snap = waitIdle(t, c, 12)
	if snap.Err != nil || len(snap.Compactions) != 1 || snap.Messages[11].Content != "Fits." {
		t.Errorf("error %v, compactions %+v", snap.Err, snap.Compactions)
	}
}

func TestCompactStopped(t *testing.T) {
	chatter := &blockingChatter{started: make(chan struct{})}
	s, c := longChat(t, &fakeModels{chatter: chatter}, 5)
	s.Compact(c, "")
	<-chatter.started
	snap := c.Snapshot()
	if !snap.Compacting || !snap.Pumping || len(snap.Messages) != 10 {
		t.Errorf("while compacting: %+v", snap)
	}
	c.Cancel()
	snap = waitIdle(t, c, 10)
	if snap.Err != nil || snap.CompactErr != nil || snap.Compacting || len(snap.Compactions) != 0 || len(snap.Messages) != 10 {
		t.Errorf("after stopping: %+v", snap)
	}
}

func TestCompactedMessage(t *testing.T) {
	var msgs []llm.Message
	for i := range 20 {
		msgs = append(msgs, llm.Message{Role: llm.User, Content: fmt.Sprintf("message %d. %s", i, strings.Repeat("é", 1900)), Images: []llm.Image{{byte(i)}}},
			llm.Message{Role: llm.Assistant, Content: fmt.Sprintf("answered %d", i)})
	}
	msgs[0].Content = "the start" + strings.Repeat("x", 9000) + "the end"
	msgs[1].ToolCalls = bigCall(0).ToolCalls
	m := compactedMessage(msgs, map[int]*Approval{3: {Tool: "bash", Detail: "rm x", Decision: decisionDenied}, 5: {Tool: "bash", Detail: "ls", Decision: decisionAllowed}}, "sum")
	for _, want := range []string{"the start", "the end\n", "some of this is left out", "<denied>\nbash: rm x\n</denied>", "<your_reply>\nanswered 19", "messages are left out", "message 19.", "<summary>\nsum\n</summary>", "[with 1 images]"} {
		if !strings.Contains(m.Content, want) {
			t.Errorf("it doesn't have %q", want)
		}
	}
	if strings.Contains(m.Content, "message 5.") || strings.Contains(m.Content, "answered 0") || strings.Contains(m.Content, "bash: ls") || len(m.Content) > 30000 {
		t.Errorf("it has too much: %d bytes", len(m.Content))
	}
	if !reflect.DeepEqual(m.Images, []llm.Image{{16}, {17}, {18}, {19}}) {
		t.Errorf("images %v", m.Images)
	}
}

func TestCompactLimit(t *testing.T) {
	for _, c := range [][3]int{{48000, 262144, 48000}, {48000, 40960, 30720}, {48000, 0, 48000}, {0, 40960, 0}} {
		if got := compactLimit(c[0], c[1]); got != c[2] {
			t.Errorf("compactLimit(%d, %d) = %d, want %d", c[0], c[1], got, c[2])
		}
	}
}

func TestCompactUIs(t *testing.T) {
	chatter := &scriptedChatter{tokens: estimate, summaries: []llm.Message{summary("The gist.")}, replies: []llm.Message{{Role: llm.Assistant, Content: "Yes."}}}
	s, c := longChat(t, &fakeModels{chatter: chatter, max: 40000, compactAt: 10000}, 5)
	m := newModel(s, nil)
	next, _ := m.Update(tea.WindowSizeMsg{Width: 100, Height: 30})
	m = next.(Model)
	m.show(c)
	view := func() string {
		next, _ := m.Update(refreshMsg{})
		m = next.(Model)
		return ansi.Strip(m.View().Content)
	}
	if v := view(); !strings.Contains(v, "█░") || !strings.Contains(v, "K/10.0K") {
		t.Errorf("no meter:\n%s", v)
	}
	srv := startWebUI(t, s)
	api := srv.URL + "/api/conversations/" + c.id
	p := openPage(t, api)
	p.until("the start", func(p *page) bool { return p.last.Context.CompactAt == 10000 && p.last.Context.Max == 40000 })
	if code, text := post(t, api+"/compact", map[string]string{"focus": ""}); code != 204 {
		t.Fatalf("%d %s", code, text)
	}
	p.until("the compaction", func(p *page) bool { return !p.last.Generating && len(p.last.Compactions) == 1 })
	if k := p.last.Compactions[0]; k.Summary != "The gist." || p.last.Context.Tokens != k.After {
		t.Errorf("compactions %+v, context %+v", k, p.last.Context)
	}
	view()
	i := slices.IndexFunc(m.cards, func(c MessageCardModel) bool { return c.Role == "compacted" })
	if want := 2 + c.Snapshot().Compactions[0].Until; i != want {
		t.Errorf("it's card %d, want %d", i, want)
	}
	m.command("/compact")
	if v := view(); m.err != nil {
		t.Errorf("/compact: %v\n%s", m.err, v)
	}
	// Its words are shown as the status.
	waitFor(t, c, "the second try", func(s Snapshot) bool { return !s.Pumping && s.CompactErr != nil })
	if v := view(); !strings.Contains(v, "too little to compact") {
		t.Errorf("the error isn't shown:\n%s", v)
	}
}
