package main

import (
	"context"
	"errors"
	"reflect"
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

	mu       sync.Mutex
	requests []*llm.ChatRequest
}

func (s *scriptedChatter) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	defer close(updates)
	s.mu.Lock()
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
	return &llm.ChatResponse{Message: reply, DoneReason: llm.DoneStop}, nil
}

type echoTool struct{}

func (echoTool) Describe() *ToolDescription {
	return (&HTTPTool{}).Describe()
}

func (echoTool) Call(ctx context.Context, in []byte) ([]byte, error) {
	return append([]byte("echo "), in...), nil
}

func TestPumpToolLoop(t *testing.T) {
	call := llm.ToolCall{ID: "c1", Name: "httprequest", Arguments: []byte(`{"url":"u"}`)}
	chatter := &scriptedChatter{replies: []llm.Message{
		{Role: llm.Assistant, Content: "Fetching.", ToolCalls: []llm.ToolCall{call}},
		{Role: llm.Assistant, Content: "Done."},
	}}
	convo := NewConversation(chatter, ConversationOptions{}, []Tool{echoTool{}})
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
	if got := convo.MessageHistory(); !reflect.DeepEqual(got, want) {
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
		h := convo.MessageHistory()
		if last := h[len(h)-1]; last.Role != llm.Assistant {
			t.Errorf("during the reply, history ends with %+v", last)
		}
		convo.AddUserMessage("again")
		if err := convo.Pump(context.Background()); err != nil {
			t.Error(err)
		}
	}
	convo = NewConversation(chatter, ConversationOptions{}, nil)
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
	if got := convo.MessageHistory(); !reflect.DeepEqual(got, want) {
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
	convo := NewConversation(chatter, ConversationOptions{}, nil)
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
	if got := convo.MessageHistory(); !reflect.DeepEqual(got, want) {
		t.Errorf("history:\n%+v\nwant:\n%+v", got, want)
	}
}
