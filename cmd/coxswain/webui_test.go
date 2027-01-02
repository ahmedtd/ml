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
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/llm"
)

// startWebUI serves the conversations of sessions until the test ends.
func startWebUI(t *testing.T, sessions *Sessions) *httptest.Server {
	t.Helper()
	files, err := fs.Sub(staticFS, "static")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	s := httptest.NewServer(newWebUI(ctx, sessions, files))
	t.Cleanup(func() {
		cancel()
		s.Close()
	})
	return s
}

// startConversation is startWebUI with a new conversation, whose API it
// returns the URL of too.
func startConversation(t *testing.T, models *fakeModels) (s *httptest.Server, api string) {
	t.Helper()
	s = startWebUI(t, testSessions(t, models, filepath.Join(t.TempDir(), "db")))
	return s, newConversationAPI(t, s)
}

func newConversationAPI(t *testing.T, s *httptest.Server) string {
	t.Helper()
	code, text := request(t, "POST", s.URL+"/api/conversations", struct{}{})
	var resp struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal([]byte(text), &resp); code != 200 || err != nil {
		t.Fatalf("new conversation: %d %s", code, text)
	}
	return s.URL + "/api/conversations/" + resp.ID
}

// page follows the conversation as the web page does.
type page struct {
	t        *testing.T
	events   *bufio.Scanner
	last     webConversation
	list     []webSummary
	messages []webMessage
}

func openPage(t *testing.T, api string) *page {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	t.Cleanup(cancel)
	req, err := http.NewRequestWithContext(ctx, "GET", api+"/events", nil)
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
		var ev webEvent
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			p.t.Fatal(err)
		}
		if ev.List != nil {
			p.list = ev.List
		}
		if ev.Conversation == nil {
			if ok(p) {
				return
			}
			continue
		}
		p.last = *ev.Conversation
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
	return request(t, "POST", url, body)
}

func request(t *testing.T, method, url string, body any) (code int, text string) {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest(method, url, bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(out)
}

func TestWebUIConversation(t *testing.T) {
	call := llm.ToolCall{ID: "c1", Name: "httprequest", Arguments: []byte(`{"url":"u"}`)}
	_, api := startConversation(t, &fakeModels{blind: true, tools: []Tool{echoTool{}}, chatter: &scriptedChatter{replies: []llm.Message{
		{Role: llm.Assistant, Thinking: "Hmm.", Content: "Fetching.", ToolCalls: []llm.ToolCall{call}},
		{Role: llm.Assistant, Content: "Done:\n\n<b>✓</b>"},
		{Role: llm.Assistant, Content: "Again."},
	}}})
	p := openPage(t, api)
	p.until("the first event", idleWith(0))
	if p.last.Model != testModel || !p.last.BlindModel || p.last.Started || !strings.HasPrefix(p.last.System, defaultSystemPrompt) {
		t.Errorf("first event %+v", p.last)
	}
	if got := p.last.Tools; len(got) != 1 || got[0].Name != "httprequest" || p.last.ToolsKnown ||
		!strings.HasPrefix(got[0].Description, "Make an HTTP request.") || !strings.Contains(got[0].Parameters, "\n\t") || !strings.Contains(got[0].Parameters, `"textBody"`) {
		t.Errorf("tools %+v, known: %v", got, p.last.ToolsKnown)
	}
	if code, text := post(t, api+"/messages", sendRequest{Text: "go"}); code != http.StatusNoContent {
		t.Fatalf("send: %d %s", code, text)
	}
	p.until("the reply", idleWith(4))
	if !p.last.ToolsKnown {
		t.Error("the tools aren't known after the model has been used")
	}
	if code, _ := post(t, api+"/messages", sendRequest{Text: "more"}); code != http.StatusNoContent {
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
	later := openPage(t, api)
	later.until("the conversation", idleWith(6))
	check("a later page", later.messages)
}

func TestWebUIStopAndQueue(t *testing.T) {
	chatter := &blockingChatter{started: make(chan struct{})}
	_, api := startConversation(t, &fakeModels{chatter: chatter})
	p := openPage(t, api)
	post(t, api+"/messages", sendRequest{Text: "hi"})
	p.until("the partial reply", func(p *page) bool {
		return p.last.Generating && len(p.messages) == 2 && p.messages[1].Content == "partial"
	})
	post(t, api+"/messages", sendRequest{Text: "wait"})
	p.until("the queued message", func(p *page) bool {
		return len(p.last.Queued) == 1 && p.last.Queued[0].Content == "wait"
	})
	if code, _ := post(t, api+"/stop", struct{}{}); code != http.StatusNoContent {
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
	_, api := startConversation(t, &fakeModels{chatter: failingChatter{}})
	p := openPage(t, api)
	post(t, api+"/messages", sendRequest{Text: "hi"})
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
	s, api := startConversation(t, &fakeModels{chatter: chatter})
	// As the page encodes it.
	body := map[string]any{"text": "what's this?", "images": []string{base64.StdEncoding.EncodeToString(png)}}
	if code, text := post(t, api+"/messages", body); code != http.StatusNoContent {
		t.Fatalf("send: %d %s", code, text)
	}
	p := openPage(t, api)
	p.until("the reply", idleWith(2))
	if got := chatter.requests[0].Messages[1].Images; len(got) != 1 || !bytes.Equal(got[0], png) {
		t.Errorf("the model got %d images, or not the one sent", len(got))
	}
	if len(p.messages[0].Images) != 1 {
		t.Fatalf("message %+v", p.messages[0])
	}
	resp, err := http.Get(api + "/images/" + p.messages[0].Images[0])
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
		if code, _ := post(t, api+"/messages", body); code != http.StatusBadRequest {
			t.Errorf("%s: status %d", name, code)
		}
	}
	if code, _ := request(t, "GET", newConversationAPI(t, s)+"/images/"+p.messages[0].Images[0], nil); code != 404 {
		t.Errorf("the image is in another conversation: %d", code)
	}
	_, blind := startConversation(t, &fakeModels{chatter: &scriptedChatter{}, blind: true})
	if code, text := post(t, blind+"/messages", body); code != http.StatusBadRequest || !strings.Contains(text, "can't see") {
		t.Errorf("image for a model without vision: %d %s", code, text)
	}
}

// TestWebUIConversations uses two conversations, with their own models and
// system prompts.
func TestWebUIConversations(t *testing.T) {
	models := &fakeModels{chatter: &scriptedChatter{replies: []llm.Message{
		{Role: llm.Assistant, Content: "One."}, {Role: llm.Assistant, Content: "Two."},
	}}}
	s, first := startConversation(t, models)
	p := openPage(t, first)
	p.until("the first event", idleWith(0))
	if len(p.list) != 1 || p.list[0].Title != "" {
		t.Errorf("list %+v", p.list)
	}
	if code, text := request(t, "PUT", first+"/system", map[string]string{"text": "Be brief."}); code != 204 {
		t.Errorf("system prompt: %d %s", code, text)
	}
	post(t, first+"/messages", sendRequest{Text: "  first\nmessage "})
	p.until("the reply", idleWith(2))
	if code, _ := request(t, "PUT", first+"/system", map[string]string{"text": "Too late."}); code != http.StatusConflict {
		t.Errorf("system prompt of a started conversation: %d", code)
	}
	if !p.last.Started || p.last.System != "Be brief." {
		t.Errorf("after starting: %+v", p.last)
	}

	second := newConversationAPI(t, s)
	if second == first {
		t.Fatal("the new conversation is the old one")
	}
	other := ModelRef{backendLocal, "hf:org/big"}
	if code, text := request(t, "PUT", second+"/model", other); code != 204 {
		t.Errorf("model: %d %s", code, text)
	}
	if code, text := request(t, "PUT", second+"/model", ModelRef{backendLocal, "hf:missing"}); code != 400 || !strings.Contains(text, "no such model") {
		t.Errorf("missing model: %d %s", code, text)
	}
	post(t, second+"/messages", sendRequest{Text: "second"})
	p2 := openPage(t, second)
	p2.until("the second reply", idleWith(2))
	if p2.last.Model != other || p2.messages[1].Content != "Two." {
		t.Errorf("second conversation %+v %+v", p2.last, p2.messages)
	}
	// The first page's list has it, and its conversation hasn't changed.
	p.until("the list", func(p *page) bool {
		return len(p.list) == 2 && p.list[0].Title == "second" && !p.list[0].Generating
	})
	if p.list[1].Title != "first message" || len(p.messages) != 2 {
		t.Errorf("list %+v, %d messages", p.list, len(p.messages))
	}
	if want := []ModelRef{testModel, other}; !slices.Equal(slices.Compact(slices.Clone(models.used)), want) {
		t.Errorf("used %v, want %v", models.used, want)
	}
	if code, text := request(t, "GET", s.URL+"/api/models", nil); code != 200 || !strings.Contains(text, `{"backend":"local","model":"hf:org/big"}`) {
		t.Errorf("models: %d %s", code, text)
	}
	if code, _ := request(t, "GET", s.URL+"/api/conversations/nope/events", nil); code != 404 {
		t.Errorf("no such conversation: %d", code)
	}
}

// TestWebUIOtherSites checks that pages of other sites can't use the API.
func TestWebUIOtherSites(t *testing.T) {
	chatter := &scriptedChatter{}
	s, api := startConversation(t, &fakeModels{chatter: chatter})
	self := strings.TrimPrefix(s.URL, "http://")
	convo := strings.TrimPrefix(api, s.URL)
	for _, tc := range []struct {
		name, method, path, host string
		headers                  map[string]string
		want                     int
	}{
		{"own page", "GET", "/", self, nil, 200},
		{"localhost", "GET", "/", "localhost:8080", nil, 200},
		{"IPv6", "GET", "/", "[::1]:8080", nil, 200},
		{"rebound name", "GET", "/", "evil.example:8080", nil, 403},
		{"rebound events", "GET", convo + "/events", "evil.example", nil, 403},
		{"rebound send", "POST", convo + "/messages", "evil.example", map[string]string{"Sec-Fetch-Site": "same-origin", "Origin": "http://evil.example"}, 403},
		{"cross-site send", "POST", convo + "/messages", self, map[string]string{"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"}, 403},
		{"old browser's cross-site send", "POST", convo + "/messages", self, map[string]string{"Origin": "https://evil.example"}, 403},
		{"another port's send", "POST", convo + "/messages", self, map[string]string{"Sec-Fetch-Site": "same-site", "Origin": "http://127.0.0.1:1"}, 403},
		{"cross-site stop", "POST", convo + "/stop", self, map[string]string{"Sec-Fetch-Site": "cross-site"}, 403},
		{"cross-site model", "PUT", convo + "/model", self, map[string]string{"Sec-Fetch-Site": "cross-site"}, 403},
		{"cross-site new conversation", "POST", "/api/conversations", self, map[string]string{"Sec-Fetch-Site": "cross-site"}, 403},
		{"rebound models", "GET", "/api/models", "evil.example", nil, 403},
		{"own stop", "POST", convo + "/stop", self, map[string]string{"Sec-Fetch-Site": "same-origin", "Origin": s.URL}, 204},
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
	s, _ := startConversation(t, &fakeModels{})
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
	convo := testConversation(&scriptedChatter{replies: make([]llm.Message, n)})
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
