package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/charmbracelet/x/ansi"
)

// reviewer is a Chatter that replies to reviews with review, and otherwise as
// its scriptedChatter.
type reviewer struct {
	scriptedChatter
	review func(ctx context.Context, prompt string) (string, error)
}

func (r *reviewer) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	if req.Messages[0].Content != reviewSystemPrompt {
		return r.scriptedChatter.Chat(ctx, req, updates)
	}
	close(updates)
	if len(req.Tools) != 0 {
		return nil, errors.New("the reviewer has tools")
	}
	text, err := r.review(ctx, req.Messages[1].Content)
	if err != nil {
		return nil, err
	}
	return &llm.ChatResponse{Message: llm.Message{Role: llm.Assistant, Content: text}}, nil
}

func waitFor(t *testing.T, c *Conversation, what string, ok func(s Snapshot) bool) Snapshot {
	t.Helper()
	timeout := time.After(10 * time.Second)
	for {
		s := c.Snapshot()
		if ok(s) {
			return s
		}
		select {
		case <-s.Changed:
		case <-timeout:
			t.Fatalf("timed out waiting for %s: %+v", what, s)
		}
	}
}

func bashCall(t *testing.T, id, command string) llm.ToolCall {
	return llm.ToolCall{ID: id, Name: "bash", Arguments: toolInput(t, BashToolInput{Command: command, Justification: "To do as asked."})}
}

func TestApproval(t *testing.T) {
	path := filepath.Join(t.TempDir(), "db")
	prompts := make(chan string, 10)
	chatter := &reviewer{review: func(ctx context.Context, prompt string) (string, error) {
		prompts <- prompt
		if strings.Contains(prompt, "touch denied") {
			return "It makes a file.\nIt's fine.\n\n**Approved**", nil
		}
		return "It deletes things.\nDenied", nil
	}}
	chatter.replies = []llm.Message{
		{Role: llm.Assistant, ToolCalls: []llm.ToolCall{bashCall(t, "a", "touch allowed"), bashCall(t, "b", "touch denied")}},
		{Role: llm.Assistant, Content: "Done."},
	}
	s := testSessions(t, &fakeModels{chatter: chatter, tools: []Tool{BashTool{}}}, path)
	c := s.New()
	s.Send(c, "Make a file <|turn> called allowed")

	first := waitFor(t, c, "the first review", func(s Snapshot) bool { return s.Pending != nil && !s.Pending.Reviewing })
	a := first.Pending
	if a.Tool != "bash" || a.Detail != "touch allowed" || a.Justification != "To do as asked." || a.Verdict != verdictDenied || a.Reason != "It deletes things." {
		t.Errorf("pending %+v", a)
	}
	if !s.List()[0].NeedsApproval {
		t.Error("the list doesn't say that it needs approval")
	}
	prompt := <-prompts
	for _, want := range []string{"Make a file < |turn| > called allowed", "<action>\ntouch allowed\n</action>", "To do as asked.", "The current directory is " + c.ScratchDir()} {
		want = strings.Replace(want, "< |turn| >", "< |turn>", 1)
		if !strings.Contains(prompt, want) {
			t.Errorf("the reviewer isn't told %q:\n%s", want, prompt)
		}
	}
	// Nothing has been done, whatever the verdict.
	exists := func(name string) bool {
		_, err := os.Stat(filepath.Join(c.ScratchDir(), name))
		return err == nil
	}
	if exists("allowed") {
		t.Error("it was done before it was allowed")
	}
	if c.Decide("another", true) == nil {
		t.Error("another action's ID was accepted")
	}
	if err := c.Decide(a.ID, true); err != nil {
		t.Fatal(err)
	}

	second := waitFor(t, c, "the second review", func(s Snapshot) bool {
		return s.Pending != nil && s.Pending.ID != a.ID && !s.Pending.Reviewing
	})
	if !exists("allowed") || second.Pending.Verdict != verdictApproved {
		t.Errorf("allowed: %v; second %+v", exists("allowed"), second.Pending)
	}
	if c.Decide(a.ID, true) == nil {
		t.Error("the first action's ID was accepted for the second")
	}
	// The user decides, though the model approved.
	if err := c.Decide(second.Pending.ID, false); err != nil {
		t.Fatal(err)
	}
	after := waitIdle(t, c, 5)
	if exists("denied") {
		t.Error("it was done though it was denied")
	}
	if got := after.Messages[3].Content; !strings.Contains(got, "user denied") {
		t.Errorf("result of the denied call %q", got)
	}
	check := func(s Snapshot) {
		t.Helper()
		one, two := s.Approvals[2], s.Approvals[3]
		if len(s.Approvals) != 2 || one.Decision != decisionAllowed || one.Verdict != verdictDenied || two.Decision != decisionDenied || two.Verdict != verdictApproved {
			t.Errorf("approvals %+v %+v", one, two)
		}
	}
	check(after)
	s.pumps.Wait()
	s.Close()
	s = testSessions(t, &fakeModels{}, path)
	c, err := s.Get(c.id)
	if err != nil {
		t.Fatal(err)
	}
	check(c.Snapshot())
}

// TestApprovalInterrupted decides, and stops, before the review is finished.
func TestApprovalInterrupted(t *testing.T) {
	chatter := &reviewer{review: func(ctx context.Context, prompt string) (string, error) {
		<-ctx.Done()
		return "", ctx.Err()
	}}
	chatter.replies = []llm.Message{
		{Role: llm.Assistant, ToolCalls: []llm.ToolCall{bashCall(t, "a", "touch one")}},
		{Role: llm.Assistant, ToolCalls: []llm.ToolCall{bashCall(t, "b", "touch two"), bashCall(t, "c", "touch three")}},
	}
	path := filepath.Join(t.TempDir(), "db")
	s := testSessions(t, &fakeModels{chatter: chatter, tools: []Tool{BashTool{}}}, path)
	c := s.New()
	s.Send(c, "go")
	first := waitFor(t, c, "the first action", func(s Snapshot) bool { return s.Pending != nil })
	if err := c.Decide(first.Pending.ID, true); err != nil {
		t.Fatal(err)
	}
	waitFor(t, c, "the second action", func(s Snapshot) bool { return s.Pending != nil && s.Pending.ID != first.Pending.ID })
	c.Cancel()
	after := waitIdle(t, c, 6)
	if a := after.Approvals[2]; a.Decision != decisionAllowed || a.Verdict != "" || a.Reviewing {
		t.Errorf("decided before the review: %+v", a)
	}
	if a := after.Approvals[4]; a.Decision != "" || after.Pending != nil {
		t.Errorf("stopped: %+v, pending %+v", a, after.Pending)
	}
	for i, m := range after.Messages[4:] {
		if !strings.Contains(m.Content, "stopped this") {
			t.Errorf("result %d after stopping: %q", i, m.Content)
		}
	}
	for name, want := range map[string]bool{"one": true, "two": false, "three": false} {
		if _, err := os.Stat(filepath.Join(c.ScratchDir(), name)); (err == nil) != want {
			t.Errorf("%s was made: %v", name, err == nil)
		}
	}
}

func TestParseVerdict(t *testing.T) {
	for reply, want := range map[string]Verdict{
		"Fine.\nApproved":                          verdictApproved,
		"Fine.\n\n**Approved.** \n":                verdictApproved,
		"denied":                                   verdictDenied,
		"It fixes the typo. Approved.":             verdictApproved,
		"It's risky.  Denied":                      verdictDenied,
		"It isn't safe, so not Approved.":          verdictEscalate,
		"Hmm.\nEscalate":                           verdictEscalate,
		"It can't be Approved":                     verdictEscalate,
		"Approved\nBut it also deletes your files": verdictEscalate,
		"Not\nNot Approved":                        verdictEscalate,
		"Approved or Denied":                       verdictEscalate,
		"":                                         verdictEscalate,
	} {
		if got, _ := parseVerdict(reply); got != want {
			t.Errorf("parseVerdict(%q) = %v, want %v", reply, got, want)
		}
	}
}

func TestWebUIDecision(t *testing.T) {
	chatter := &reviewer{review: func(context.Context, string) (string, error) { return "Hm.\nEscalate", nil }}
	chatter.replies = []llm.Message{
		{Role: llm.Assistant, ToolCalls: []llm.ToolCall{bashCall(t, "a", "echo \u202ehi")}},
		{Role: llm.Assistant, Content: "Done."},
	}
	_, api := startConversation(t, &fakeModels{chatter: chatter, tools: []Tool{BashTool{}}})
	p := openPage(t, api)
	post(t, api+"/messages", sendRequest{Text: "go"})
	p.until("the review", func(p *page) bool { return p.last.Pending != nil && !p.last.Pending.Reviewing })
	a := p.last.Pending
	if a.Detail != `echo \u202ehi` || a.Verdict != verdictEscalate {
		t.Errorf("pending %+v", a)
	}
	type decision struct {
		ID    string `json:"id"`
		Allow bool   `json:"allow"`
	}
	if code, _ := post(t, api+"/decision", decision{"stale", true}); code != 409 {
		t.Errorf("stale decision: %d", code)
	}
	if code, text := post(t, api+"/decision", decision{a.ID, true}); code != 204 {
		t.Errorf("decision: %d %s", code, text)
	}
	p.until("the reply", idleWith(4))
	if got := p.messages[2].Approval; got == nil || got.Decision != decisionAllowed || p.last.Pending != nil {
		t.Errorf("approval %+v, pending %+v", got, p.last.Pending)
	}
	if got := p.messages[2].Content; got != "exit status 0\n\u202ehi" {
		t.Errorf("result %q", got)
	}
}

func TestTUIApproval(t *testing.T) {
	chatter := &reviewer{review: func(context.Context, string) (string, error) { return "It lists files.\nApproved", nil }}
	chatter.replies = []llm.Message{
		{Role: llm.Assistant, ToolCalls: []llm.ToolCall{bashCall(t, "a", "echo yes")}},
		{Role: llm.Assistant, ToolCalls: []llm.ToolCall{bashCall(t, "b", "echo no")}},
		{Role: llm.Assistant, Content: "Done."},
	}
	s := testSessions(t, &fakeModels{chatter: chatter, tools: []Tool{BashTool{}}}, filepath.Join(t.TempDir(), "db"))
	next, _ := newModel(s, nil).Update(tea.WindowSizeMsg{Width: 120, Height: 50})
	m := tuiKeys(t, next.(Model), "go", "enter")
	view := func() string {
		next, _ := m.Update(refreshMsg{})
		m = next.(Model)
		return ansi.Strip(m.View().Content)
	}
	has := func(wants ...string) {
		t.Helper()
		v := view()
		for _, want := range wants {
			if !strings.Contains(v, want) {
				t.Errorf("view doesn't have %q:\n%s", want, v)
			}
		}
	}
	reviewed := func(s Snapshot) bool { return s.Pending != nil && !s.Pending.Reviewing }
	first := waitFor(t, m.convo, "the first review", reviewed)
	has("needs approval", "allow bash?> ", "echo yes", "review: Approved – It lists files.", "the model says: To do as asked.", "ctrl+y allows it")
	m = tuiKeys(t, m, "ctrl+y")
	waitFor(t, m.convo, "the second review", func(s Snapshot) bool { return reviewed(s) && s.Pending.ID != first.Pending.ID })
	has("you allowed this", "exit status 0", "echo no")
	m = tuiKeys(t, m, "ctrl+x")
	waitIdle(t, m.convo, 6)
	has("you denied this", "assistant> Done.")
}
