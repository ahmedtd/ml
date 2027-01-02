package main

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
)

// scriptedChatter replies with its replies in turn, streaming each one's
// content a character at a time, and records the requests.
type scriptedChatter struct {
	replies []llm.Message
	// beforeReply, if set, is called before each reply is generated.
	beforeReply func(i int)
	// titles are its replies to requests for titles, in turn, and then "".
	// Those requests are in titleRequests, and not in requests.
	titles        []string
	titleRequests []*llm.ChatRequest

	// summaries are its replies to requests to compact, in turn, and those
	// requests are in summaryRequests, and not in requests.
	summaries       []llm.Message
	summaryRequests []*llm.ChatRequest
	// tokens, if set, is the size of a prompt that it reports.
	tokens func(req *llm.ChatRequest) int

	mu       sync.Mutex
	requests []*llm.ChatRequest
}

func (s *scriptedChatter) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	defer close(updates)
	s.mu.Lock()
	if req.Messages[0].Content == titleSystemPrompt {
		defer s.mu.Unlock()
		i := len(s.titleRequests)
		s.titleRequests = append(s.titleRequests, req)
		reply := llm.Message{Role: llm.Assistant}
		if i < len(s.titles) {
			reply.Content = s.titles[i]
		}
		return &llm.ChatResponse{Message: reply, DoneReason: llm.DoneStop}, nil
	}
	if strings.Contains(req.Messages[len(req.Messages)-1].Content, compactPrompt) {
		defer s.mu.Unlock()
		i := len(s.summaryRequests)
		s.summaryRequests = append(s.summaryRequests, req)
		if i >= len(s.summaries) {
			return nil, errors.New("no summary")
		}
		return &llm.ChatResponse{Message: s.summaries[i], DoneReason: llm.DoneStop}, nil
	}
	i := len(s.requests)
	s.requests = append(s.requests, req)
	s.mu.Unlock()
	if s.beforeReply != nil {
		s.beforeReply(i)
	}
	reply := s.replies[i]
	for _, r := range reply.Content {
		updates <- llm.Delta{Content: string(r)}
	}
	resp := &llm.ChatResponse{Message: reply, DoneReason: llm.DoneStop}
	if s.tokens != nil {
		resp.PromptTokens, resp.ReplyTokens = s.tokens(req), 10
	}
	return resp, nil
}

// fakeModels is a modelSource whose models are all chatter, and records which
// were used.
type fakeModels struct {
	chatter llm.Chatter
	tools   []Tool
	blind   bool
	// max and compactAt are what context returns.
	max, compactAt int

	mu   sync.Mutex
	used []ModelRef
}

func (f *fakeModels) acquire(ctx context.Context, ref ModelRef) (*backend, func(), error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.used = append(f.used, ref)
	return &backend{chatter: f.chatter, tools: f.tools, vision: !f.blind}, func() {}, nil
}

func (f *fakeModels) check(ctx context.Context, ref ModelRef) error {
	if ref.Model == "hf:missing" {
		return errors.New("no such model")
	}
	return nil
}

func (f *fakeModels) vision(ref ModelRef) (can, known bool) { return !f.blind, true }

func (f *fakeModels) toolsFor(ref ModelRef) (tools []Tool, known bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.tools, slices.Contains(f.used, ref)
}

func (f *fakeModels) context(ref ModelRef) (most, compactAt int) { return f.max, f.compactAt }

func (f *fakeModels) available(ctx context.Context) []ModelRef {
	return []ModelRef{{backendLocal, "hf:org/small"}, {backendLocal, "hf:org/big"}}
}

// testConversation returns a conversation with chatter that isn't saved, and
// has no system prompt.
func testConversation(chatter llm.Chatter, tools ...Tool) *Conversation {
	return newConversation(&fakeModels{chatter: chatter, tools: tools}, storedConversation{ID: "test"}, nil)
}

type echoTool struct{}

func (echoTool) Describe() *ToolDescription {
	return (&HTTPTool{}).Describe()
}

func (echoTool) Call(ctx context.Context, env ToolEnv, in []byte) (ToolResult, error) {
	return ToolResult{Text: "echo " + string(in)}, nil
}

func TestPumpToolLoop(t *testing.T) {
	call := llm.ToolCall{ID: "c1", Name: "httprequest", Arguments: []byte(`{"url":"u"}`)}
	chatter := &scriptedChatter{replies: []llm.Message{
		{Role: llm.Assistant, Content: "Fetching.", ToolCalls: []llm.ToolCall{call}},
		{Role: llm.Assistant, Content: "Done."},
	}}
	convo := testConversation(chatter, echoTool{})
	convo.AddUserMessage("go")
	if err := convo.Pump(context.Background()); err != nil {
		t.Fatal(err)
	}

	want := []llm.Message{
		{Role: llm.User, Content: "go"},
		{Role: llm.Assistant, Content: "Fetching.", ToolCalls: []llm.ToolCall{call}},
		{Role: llm.Tool, ToolCallID: "c1", ToolName: "httprequest", Content: `echo {"url":"u"}`},
		{Role: llm.Assistant, Content: "Done."},
	}
	if got := convo.Snapshot().Messages; !reflect.DeepEqual(got, want) {
		t.Errorf("history:\n%+v\nwant:\n%+v", got, want)
	}
	if len(chatter.requests) != 2 {
		t.Fatalf("%d requests, want 2", len(chatter.requests))
	}
	if got := chatter.requests[1].Messages; !reflect.DeepEqual(got, want[:3]) {
		t.Errorf("second request's messages:\n%+v\nwant:\n%+v", got, want[:3])
	}
	if tools := chatter.requests[0].Tools; len(tools) != 1 || tools[0].Name != "httprequest" || len(tools[0].Parameters) == 0 {
		t.Errorf("tools %+v", tools)
	}
}

func TestPumpPartialAndConcurrentInput(t *testing.T) {
	var convo *Conversation
	chatter := &scriptedChatter{replies: []llm.Message{
		{Role: llm.Assistant, Content: "One."},
		{Role: llm.Assistant, Content: "Two."},
	}}
	chatter.beforeReply = func(i int) {
		if i != 0 {
			return
		}
		// While the first reply is being generated, it shows in the
		// history, and another message and Pump come in.
		h := convo.Snapshot().Messages
		if last := h[len(h)-1]; last.Role != llm.Assistant {
			t.Errorf("during the reply, history ends with %+v", last)
		}
		convo.AddUserMessage("again")
		if err := convo.Pump(context.Background()); err != nil {
			t.Error(err)
		}
	}
	convo = testConversation(chatter)
	convo.AddUserMessage("hi")
	if err := convo.Pump(context.Background()); err != nil {
		t.Fatal(err)
	}

	want := []llm.Message{
		{Role: llm.User, Content: "hi"},
		{Role: llm.Assistant, Content: "One."},
		{Role: llm.User, Content: "again"},
		{Role: llm.Assistant, Content: "Two."},
	}
	if got := convo.Snapshot().Messages; !reflect.DeepEqual(got, want) {
		t.Errorf("history:\n%+v\nwant:\n%+v", got, want)
	}
}

// blockingChatter streams "partial", then waits for ctx to be cancelled.
type blockingChatter struct{ started chan struct{} }

func (b *blockingChatter) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	defer close(updates)
	updates <- llm.Delta{Content: "partial"}
	close(b.started)
	<-ctx.Done()
	return &llm.ChatResponse{Message: llm.Message{Role: llm.Assistant, Content: "partial"}}, ctx.Err()
}

func TestPumpCancel(t *testing.T) {
	chatter := &blockingChatter{started: make(chan struct{})}
	convo := testConversation(chatter)
	convo.AddUserMessage("hi")
	go func() {
		<-chatter.started
		if !convo.Pumping() {
			t.Error("not Pumping during the reply")
		}
		convo.Cancel()
	}()
	if err := convo.Pump(context.Background()); !errors.Is(err, context.Canceled) {
		t.Fatalf("Pump: %v, want context.Canceled", err)
	}
	if convo.Pumping() {
		t.Error("still Pumping after Pump returned")
	}
	want := []llm.Message{{Role: llm.User, Content: "hi"}, {Role: llm.Assistant, Content: "partial"}}
	if got := convo.Snapshot().Messages; !reflect.DeepEqual(got, want) {
		t.Errorf("history:\n%+v\nwant:\n%+v", got, want)
	}
}
