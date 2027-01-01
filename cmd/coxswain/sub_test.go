package main

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/llm"
)

// waitList waits until ok of the list of conversations.
func waitList(t *testing.T, s *Sessions, what string, ok func(list []Summary) bool) {
	t.Helper()
	timeout := time.After(10 * time.Second)
	for {
		changed := s.Changed()
		list := s.List()
		if ok(list) {
			return
		}
		select {
		case <-changed:
		case <-timeout:
			t.Fatalf("timed out waiting for %s: %+v", what, list)
		}
	}
}

func replies(n int) []llm.Message {
	out := make([]llm.Message, n)
	for i := range out {
		out[i] = llm.Message{Role: llm.Assistant, Content: "Sure."}
	}
	return out
}

func TestSuggestTitle(t *testing.T) {
	path := filepath.Join(t.TempDir(), "db")
	chatter := &scriptedChatter{replies: replies(3), titles: []string{"UNCLEAR", "**Title:** \"Growing Tomatoes Indoors.\"\nIt's about tomatoes."}}
	s := testSessions(t, &fakeModels{chatter: chatter, tools: []Tool{echoTool{}}}, path)
	c := s.New()
	send := func(text string, messages int) {
		t.Helper()
		if err := s.Send(c, text); err != nil {
			t.Fatal(err)
		}
		waitIdle(t, c, messages)
	}
	send("hi", 2)
	waitList(t, s, "the first try", func(list []Summary) bool {
		subs := s.Subs(c.id)
		return len(subs) == 1 && !subs[0].Pumping && list[0].Title == "hi"
	})
	s.pumps.Wait()
	send("How do I grow tomatoes indoors?", 4)
	waitList(t, s, "the title", func(list []Summary) bool { return list[0].Title == "Growing Tomatoes Indoors" })
	s.pumps.Wait()
	// It has one now.
	send("Thanks", 6)
	s.pumps.Wait()

	if len(chatter.titleRequests) != 2 {
		t.Fatalf("%d requests for titles, want 2", len(chatter.titleRequests))
	}
	req := chatter.titleRequests[1]
	if len(req.Tools) != 0 || req.Think || req.MaxTokens == 0 || len(req.Messages) != 2 ||
		!strings.Contains(req.Messages[1].Content, "user: How do I grow tomatoes indoors?") {
		t.Errorf("request for a title %+v", req)
	}
	// The conversation's own requests have nothing of them.
	if got := chatter.requests[2].Messages; len(got) != 6 || !strings.HasPrefix(got[0].Content, defaultSystemPrompt) {
		t.Errorf("the third request %+v", got)
	}

	check := func(s *Sessions) {
		t.Helper()
		list := s.List()
		if len(list) != 1 || list[0].Title != "Growing Tomatoes Indoors" {
			t.Errorf("list %+v", list)
		}
		subs := s.Subs(c.id)
		if len(subs) != 2 || subs[0].Purpose != "title" {
			t.Fatalf("sub-conversations %+v", subs)
		}
		sub, err := s.Get(subs[0].ID)
		if err != nil {
			t.Fatal(err)
		}
		if got := sub.Snapshot().Messages; len(got) != 2 || got[1].Content != "UNCLEAR" {
			t.Errorf("sub-conversation %+v", got)
		}
		if sub.ScratchDir() != c.ScratchDir() {
			t.Errorf("sub-conversation's scratch directory is %s", sub.ScratchDir())
		}
		if s.Send(sub, "hi") != errReadOnly || s.SetModel(context.Background(), sub, testModel) != errReadOnly {
			t.Error("a sub-conversation isn't read-only")
		}
	}
	check(s)
	s.Close()
	check(testSessions(t, &fakeModels{chatter: chatter}, path))
}

func TestTitleTries(t *testing.T) {
	chatter := &scriptedChatter{replies: replies(5)}
	s := testSessions(t, &fakeModels{chatter: chatter}, filepath.Join(t.TempDir(), "db"))
	c := s.New()
	for i := range 5 {
		if err := s.Send(c, "hi"); err != nil {
			t.Fatal(err)
		}
		waitIdle(t, c, 2*(i+1))
		s.pumps.Wait()
	}
	if n := len(chatter.titleRequests); n != maxTitleTries {
		t.Fatalf("%d requests for titles, want %d", n, maxTitleTries)
	}
	for i, req := range chatter.titleRequests {
		if got, want := strings.Contains(req.Messages[1].Content, unclear), i < maxTitleTries-1; got != want {
			t.Errorf("try %d may be %s: %v", i+1, unclear, got)
		}
	}
}

// slowTitles is a Chatter whose titles take until ctx is done, but for the
// last.
type slowTitles struct {
	scriptedChatter
	asked chan struct{}
}

func (c *slowTitles) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	if req.Messages[0].Content == titleSystemPrompt && len(c.asked) < cap(c.asked) {
		close(updates)
		c.asked <- struct{}{}
		<-ctx.Done()
		return nil, ctx.Err()
	}
	return c.scriptedChatter.Chat(ctx, req, updates)
}

// TestTitleYields checks that a message from the user takes the place of a
// request for a title, which is made again later.
func TestTitleYields(t *testing.T) {
	// More cancelled tries than there can be that aren't.
	const cancelled = maxTitleTries + 1
	chatter := &slowTitles{asked: make(chan struct{}, cancelled)}
	chatter.replies, chatter.titles = replies(cancelled+1), []string{"A Title"}
	s := testSessions(t, &fakeModels{chatter: chatter}, filepath.Join(t.TempDir(), "db"))
	c := s.New()
	for i := range cancelled + 1 {
		if err := s.Send(c, "hello"); err != nil {
			t.Fatal(err)
		}
		waitIdle(t, c, 2*(i+1))
		// Until it's asking.
		start := time.Now()
		for len(chatter.asked) < min(i+1, cancelled) {
			if time.Since(start) > 10*time.Second {
				t.Fatalf("no title was asked for after message %d", i+1)
			}
			time.Sleep(time.Millisecond)
		}
	}
	waitList(t, s, "the title", func(list []Summary) bool { return list[0].Title == "A Title" })
}

func TestCleanTitle(t *testing.T) {
	for reply, want := range map[string]string{
		"Baking Sourdough Bread":         "Baking Sourdough Bread",
		"\n  # \"Baking Bread.\" \nMore": "Baking Bread",
		"Title: Why C++ Uses ::":         "Why C++ Uses ::",
		"UNCLEAR":                        "",
		"unclear.":                       "",
		"":                               "",
		"Evil \x1b[31mTitle":             "Evil [31mTitle",
		"éclair recipes":                 "Éclair recipes",
		"“Café Déjà Vu”":                 "Café Déjà Vu",
		strings.Repeat("long ", 30):      "L" + strings.Repeat("ong l", 11) + "ong…",
	} {
		if got := cleanTitle(reply); got != want {
			t.Errorf("cleanTitle(%q) = %q, want %q", reply, got, want)
		}
	}
}
