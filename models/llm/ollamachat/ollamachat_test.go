package ollamachat

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
	olapi "github.com/ollama/ollama/api"
)

// fakeServer serves /api/chat with chunks, after recording the request, and
// /api/show with params.
func fakeServer(t *testing.T, chunks []string, params string, got *map[string]any) *Chatter {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/api/chat", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(body, got); err != nil {
			t.Errorf("request body %s: %v", body, err)
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		for _, c := range chunks {
			io.WriteString(w, c+"\n")
		}
	})
	mux.HandleFunc("/api/show", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"parameters": params, "capabilities": []string{"completion", "tools"}})
	})
	mux.HandleFunc("/api/ps", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"models": []map[string]any{{"name": "other:1", "context_length": 99}, {"name": "m:1", "context_length": 4096}}})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	u, _ := url.Parse(srv.URL)
	return New(olapi.NewClient(u, srv.Client()), "m:1")
}

func TestChat(t *testing.T) {
	var got map[string]any
	c := fakeServer(t, []string{
		`{"message":{"role":"assistant","thinking":"Hmm."}}`,
		`{"message":{"role":"assistant","content":"Let me "}}`,
		`{"message":{"role":"assistant","content":"look.","tool_calls":[{"id":"c2","function":{"name":"get","arguments":{"url":"x"}}}]}}`,
		`{"message":{"role":"assistant"},"done":true,"done_reason":"stop","prompt_eval_count":30,"prompt_eval_cached_count":20,"eval_count":7}`,
	}, "", &got)

	req := &llm.ChatRequest{
		Messages: []llm.Message{
			{Role: llm.User, Content: "hi"},
			{Role: llm.Assistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "get", Arguments: []byte(`{"url":"y"}`)}}},
			{Role: llm.Tool, ToolCallID: "c1", ToolName: "get", Content: "out"},
		},
		Think:     true,
		Sampler:   llm.Sampler{Temperature: 0, TopK: 5},
		MaxTokens: 100,
		Tools: []llm.ToolSpec{{
			Name: "get", Description: "Gets.",
			Parameters: []byte(`{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}`),
		}},
	}
	updates := make(chan llm.Delta)
	var deltas []llm.Delta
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

	wantDeltas := []llm.Delta{{Thinking: "Hmm."}, {Content: "Let me "}, {Content: "look."}}
	if !reflect.DeepEqual(deltas, wantDeltas) {
		t.Errorf("deltas %+v, want %+v", deltas, wantDeltas)
	}
	want := &llm.ChatResponse{
		Message: llm.Message{
			Role: llm.Assistant, Thinking: "Hmm.", Content: "Let me look.",
			ToolCalls: []llm.ToolCall{{ID: "c2", Name: "get", Arguments: []byte(`{"url":"x"}`)}},
		},
		DoneReason:      llm.DoneStop,
		PromptTokens:    30,
		PromptEvaluated: 10,
		ReplyTokens:     7,
	}
	if !reflect.DeepEqual(resp, want) {
		t.Errorf("response %+v, want %+v", resp, want)
	}

	// What the server was sent.
	if got["model"] != "m:1" || got["think"] != true || got["stream"] != true {
		t.Errorf("model, think, stream: %v, %v, %v", got["model"], got["think"], got["stream"])
	}
	opts := got["options"].(map[string]any)
	for k, v := range map[string]any{"temperature": 0.0, "top_k": 5.0, "top_p": 1.0, "num_predict": 100.0} {
		if opts[k] != v {
			t.Errorf("option %s: %v, want %v", k, opts[k], v)
		}
	}
	msgs := got["messages"].([]any)
	call := msgs[1].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
	if call["id"] != "c1" || !reflect.DeepEqual(call["function"].(map[string]any)["arguments"], map[string]any{"url": "y"}) {
		t.Errorf("tool call sent as %v", call)
	}
	if r := msgs[2].(map[string]any); r["role"] != "tool" || r["tool_call_id"] != "c1" || r["tool_name"] != "get" {
		t.Errorf("tool result sent as %v", r)
	}
	fn := got["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)
	params := fn["parameters"].(map[string]any)
	if fn["name"] != "get" || params["type"] != "object" || params["properties"].(map[string]any)["url"] == nil {
		t.Errorf("tool sent as %v", fn)
	}
}

func TestChatCancel(t *testing.T) {
	// The server sends the start of the reply, then waits, as it would in
	// the middle of generating one.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		io.WriteString(w, `{"message":{"role":"assistant","content":"a"}}`+"\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	c := New(olapi.NewClient(u, srv.Client()), "m:1")

	ctx, cancel := context.WithCancel(context.Background())
	updates := make(chan llm.Delta)
	go func() {
		<-updates
		cancel()
		for range updates {
		}
	}()
	resp, err := c.Chat(ctx, &llm.ChatRequest{Messages: []llm.Message{{Role: llm.User, Content: "hi"}}}, updates)
	if err != context.Canceled {
		t.Fatalf("error %v, want context.Canceled", err)
	}
	if resp == nil || resp.Message.Content != "a" {
		t.Errorf("response %+v, want the reply so far", resp)
	}
}

func TestInfo(t *testing.T) {
	var got map[string]any
	c := fakeServer(t, nil, "temperature                    1\ntop_k                          64\nstop                           \"<end>\"\n", &got)
	info, err := c.Info(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if info.Thinking || !info.Tools {
		t.Errorf("thinking, tools: %v, %v; want false, true", info.Thinking, info.Tools)
	}
	if info.MaxContext != 4096 {
		t.Errorf("max context %d, want 4096", info.MaxContext)
	}
	s := info.Sampler
	want := llm.Sampler{Temperature: 1, TopK: 64, TopP: 0.9, RepeatPenalty: 1, RepeatLastN: 64}
	// Ollama's defaults are float32s.
	s.TopP = float64(float32(s.TopP))
	want.TopP = float64(float32(want.TopP))
	if !reflect.DeepEqual(s, want) {
		t.Errorf("sampler %+v, want %+v", s, want)
	}
}
