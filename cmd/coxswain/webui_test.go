package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json/v2"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/llm"
)

// startWebUI serves a conversation with chatter until the test ends.
func startWebUI(t *testing.T, chatter llm.Chatter, vision bool) *httptest.Server {
	t.Helper()
	files, err := fs.Sub(staticFS, "static")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	ui := newWebUI(ctx, NewConversation(chatter, ConversationOptions{}, []Tool{echoTool{}}), "test-model", vision, files)
	s := httptest.NewServer(ui)
	t.Cleanup(func() {
		cancel()
		s.Close()
		ui.wait()
	})
	return s
}

// page follows the conversation as the web page does.
type page struct {
	t        *testing.T
	events   *bufio.Scanner
	last     webEvent
	messages []webMessage
}

func openPage(t *testing.T, s *httptest.Server) *page {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	t.Cleanup(cancel)
	req, err := http.NewRequestWithContext(ctx, "GET", s.URL+"/api/events", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	if got := resp.Header.Get("Content-Type"); got != "text/event-stream" {
		t.Errorf("events have type %q", got)
	}
	p := &page{t: t, events: bufio.NewScanner(resp.Body)}
	p.events.Buffer(nil, 1<<20)
	return p
}

// until reads events until ok.
func (p *page) until(what string, ok func(p *page) bool) {
	p.t.Helper()
	for p.events.Scan() {
		data, isData := strings.CutPrefix(p.events.Text(), "data: ")
		if !isData {
			continue
		}
		p.last = webEvent{}
		if err := json.Unmarshal([]byte(data), &p.last); err != nil {
			p.t.Fatal(err)
		}
		if p.last.Start > len(p.messages) {
			p.t.Fatalf("event starts at message %d, but there are %d", p.last.Start, len(p.messages))
		}
		p.messages = append(p.messages[:p.last.Start:p.last.Start], p.last.Messages...)
		if ok(p) {
			return
		}
	}
	p.t.Fatalf("events ended (%v) before %s; the last was %+v", p.events.Err(), what, p.last)
}

func idleWith(n int) func(p *page) bool {
	return func(p *page) bool { return !p.last.Generating && len(p.messages) == n }
}

func post(t *testing.T, url string, body any) (code int, text string) {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(url, "application/json", bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(out)
}

func TestWebUIConversation(t *testing.T) {
	call := llm.ToolCall{ID: "c1", Name: "httprequest", Arguments: []byte(`{"url":"u"}`)}
	s := startWebUI(t, &scriptedChatter{replies: []llm.Message{
		{Role: llm.Assistant, Thinking: "Hmm.", Content: "Fetching.", ToolCalls: []llm.ToolCall{call}},
		{Role: llm.Assistant, Content: "Done:\n\n<b>✓</b>"},
		{Role: llm.Assistant, Content: "Again."},
	}}, false)
	p := openPage(t, s)
	p.until("the first event", idleWith(0))
	if p.last.Model != "test-model" || p.last.Vision {
		t.Errorf("first event %+v", p.last)
	}
	if code, text := post(t, s.URL+"/api/messages", sendRequest{Text: "go"}); code != http.StatusNoContent {
		t.Fatalf("send: %d %s", code, text)
	}
	p.until("the reply", idleWith(4))
	if code, _ := post(t, s.URL+"/api/messages", sendRequest{Text: "more"}); code != http.StatusNoContent {
		t.Fatalf("second send: %d", code)
	}
	p.until("the second reply", idleWith(6))

	want := []webMessage{
		{Role: "user", Content: "go"},
		{Role: "assistant", Thinking: "Hmm.", Content: "Fetching.", ToolCalls: []webToolCall{{"httprequest", `{"url":"u"}`}}},
		{Role: "tool", ToolName: "httprequest", Content: `echo {"url":"u"}`},
		{Role: "assistant", Content: "Done:\n\n<b>✓</b>"},
		{Role: "user", Content: "more"},
		{Role: "assistant", Content: "Again."},
	}
	check := func(name string, got []webMessage) {
		t.Helper()
		for i := range got {
			if len(got[i].Images) == 0 {
				got[i].Images = nil
			}
			if len(got[i].ToolCalls) == 0 {
				got[i].ToolCalls = nil
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s has\n%+v\nwant\n%+v", name, got, want)
		}
	}
	check("the page", p.messages)
	// A page opened later sees the same.
	later := openPage(t, s)
	later.until("the conversation", idleWith(6))
	check("a later page", later.messages)
}

func TestWebUIStopAndQueue(t *testing.T) {
	chatter := &blockingChatter{started: make(chan struct{})}
	s := startWebUI(t, chatter, false)
	p := openPage(t, s)
	post(t, s.URL+"/api/messages", sendRequest{Text: "hi"})
	p.until("the partial reply", func(p *page) bool {
		return p.last.Generating && len(p.messages) == 2 && p.messages[1].Content == "partial"
	})
	post(t, s.URL+"/api/messages", sendRequest{Text: "wait"})
	p.until("the queued message", func(p *page) bool {
		return len(p.last.Queued) == 1 && p.last.Queued[0].Content == "wait"
	})
	if code, _ := post(t, s.URL+"/api/stop", struct{}{}); code != http.StatusNoContent {
		t.Errorf("stop: %d", code)
	}
	p.until("the reply to stop", func(p *page) bool { return !p.last.Generating })
	if !p.last.Stopped || p.last.Error != "" || p.messages[1].Content != "partial" {
		t.Errorf("after stopping: %+v", p.last)
	}
}

type failingChatter struct{}

func (failingChatter) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	close(updates)
	return nil, errors.New("out of memory")
}

func TestWebUIError(t *testing.T) {
	s := startWebUI(t, failingChatter{}, false)
	p := openPage(t, s)
	post(t, s.URL+"/api/messages", sendRequest{Text: "hi"})
	p.until("the error", func(p *page) bool { return !p.last.Generating && p.last.Error != "" })
	if !strings.Contains(p.last.Error, "out of memory") || p.last.Stopped {
		t.Errorf("event %+v", p.last)
	}
}

func TestWebUIImages(t *testing.T) {
	png, err := os.ReadFile(shapes)
	if err != nil {
		t.Fatal(err)
	}
	chatter := &scriptedChatter{replies: []llm.Message{{Role: llm.Assistant, Content: "Shapes."}}}
	s := startWebUI(t, chatter, true)
	// As the page encodes it.
	body := map[string]any{"text": "what's this?", "images": []string{base64.StdEncoding.EncodeToString(png)}}
	if code, text := post(t, s.URL+"/api/messages", body); code != http.StatusNoContent {
		t.Fatalf("send: %d %s", code, text)
	}
	p := openPage(t, s)
	p.until("the reply", idleWith(2))
	if got := chatter.requests[0].Messages[0].Images; len(got) != 1 || !bytes.Equal(got[0], png) {
		t.Errorf("the model got %d images, or not the one sent", len(got))
	}
	if len(p.messages[0].Images) != 1 {
		t.Fatalf("message %+v", p.messages[0])
	}
	resp, err := http.Get(s.URL + "/api/images/" + p.messages[0].Images[0])
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	got, _ := io.ReadAll(resp.Body)
	if resp.Header.Get("Content-Type") != "image/png" || !bytes.Equal(got, png) {
		t.Errorf("image is %s, %d bytes, or not the one sent", resp.Header.Get("Content-Type"), len(got))
	}

	for name, body := range map[string]sendRequest{
		"blank":        {Text: " \n"},
		"not an image": {Text: "hi", Images: [][]byte{[]byte("<svg/>")}},
	} {
		if code, _ := post(t, s.URL+"/api/messages", body); code != http.StatusBadRequest {
			t.Errorf("%s: status %d", name, code)
		}
	}
	blind := startWebUI(t, &scriptedChatter{}, false)
	if code, text := post(t, blind.URL+"/api/messages", body); code != http.StatusBadRequest || !strings.Contains(text, "can't see") {
		t.Errorf("image for a model without vision: %d %s", code, text)
	}
}

// TestWebUIOtherSites checks that pages of other sites can't use the API.
func TestWebUIOtherSites(t *testing.T) {
	chatter := &scriptedChatter{}
	s := startWebUI(t, chatter, false)
	self := strings.TrimPrefix(s.URL, "http://")
	for _, tc := range []struct {
		name, method, path, host string
		headers                  map[string]string
		want                     int
	}{
		{"own page", "GET", "/", self, nil, 200},
		{"localhost", "GET", "/", "localhost:8080", nil, 200},
		{"IPv6", "GET", "/", "[::1]:8080", nil, 200},
		{"rebound name", "GET", "/", "evil.example:8080", nil, 403},
		{"rebound events", "GET", "/api/events", "evil.example", nil, 403},
		{"rebound send", "POST", "/api/messages", "evil.example", map[string]string{"Sec-Fetch-Site": "same-origin", "Origin": "http://evil.example"}, 403},
		{"cross-site send", "POST", "/api/messages", self, map[string]string{"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"}, 403},
		{"old browser's cross-site send", "POST", "/api/messages", self, map[string]string{"Origin": "https://evil.example"}, 403},
		{"another port's send", "POST", "/api/messages", self, map[string]string{"Sec-Fetch-Site": "same-site", "Origin": "http://127.0.0.1:1"}, 403},
		{"cross-site stop", "POST", "/api/stop", self, map[string]string{"Sec-Fetch-Site": "cross-site"}, 403},
		{"own stop", "POST", "/api/stop", self, map[string]string{"Sec-Fetch-Site": "same-origin", "Origin": s.URL}, 204},
	} {
		req, err := http.NewRequest(tc.method, s.URL+tc.path, strings.NewReader(`{"text":"hi"}`))
		if err != nil {
			t.Fatal(err)
		}
		req.Host = tc.host
		for k, v := range tc.headers {
			req.Header.Set(k, v)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != tc.want {
			t.Errorf("%s: status %d, want %d", tc.name, resp.StatusCode, tc.want)
		}
	}
	if len(chatter.requests) != 0 {
		t.Errorf("the model got %d requests", len(chatter.requests))
	}
}

// TestWebUIStatic checks that every static file is served, and that the files
// they refer to exist.
func TestWebUIStatic(t *testing.T) {
	s := startWebUI(t, &scriptedChatter{}, false)
	get := func(path string) int {
		resp, err := http.Get(s.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	refs := regexp.MustCompile(`(?:src|href)="([^"]+)"|from '\./([^']+)'`)
	err := fs.WalkDir(staticFS, "static", func(name string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		if code := get(strings.TrimPrefix(name, "static")); code != 200 {
			t.Errorf("%s: status %d", name, code)
		}
		if strings.Contains(name, "vendor") {
			return nil
		}
		b, err := staticFS.ReadFile(name)
		if err != nil {
			return err
		}
		for _, m := range refs.FindAllStringSubmatch(string(b), -1) {
			if ref := m[1] + m[2]; get("/"+ref) != 200 {
				t.Errorf("%s refers to %s, which isn't served", name, ref)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"/missing.js", "/vendor", "/vendor/", "/..%2fwebui.go"} {
		if code := get(path); code != 404 {
			t.Errorf("%s: status %d, want 404", path, code)
		}
	}
}

// TestPumpEachMessageOnce adds each message as soon as the reply to the last
// is in the history, when its Pump may not have returned yet, and checks that
// it's replied to all the same, and only once.
func TestPumpEachMessageOnce(t *testing.T) {
	const n = 500
	convo := NewConversation(&scriptedChatter{replies: make([]llm.Message, n)}, ConversationOptions{}, nil)
	var pumps sync.WaitGroup
	for i := range n {
		convo.AddUserMessage("hi")
		pumps.Go(func() { convo.Pump(context.Background()) })
		// Waiting for a change would take longer than Pump does to return.
		start := time.Now()
		for convo.Snapshot().Settled < 2*(i+1) {
			if time.Since(start) > 5*time.Second {
				t.Fatalf("message %d is stuck: %+v", i, convo.Snapshot().Queued)
			}
		}
	}
	pumps.Wait()
	if s := convo.Snapshot(); s.Settled != 2*n {
		t.Errorf("%d messages and replies, want %d", s.Settled, 2*n)
	}
}
