package main

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"flag"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
	"uuid"

	"github.com/ahmedtd/ml/models/llm"
	"go.etcd.io/bbolt"
)

var testModel = ModelRef{backendLocal, "hf:org/default"}

// testSessions opens the Sessions saved at path, until the test ends, or
// Close.
func testSessions(t *testing.T, models *fakeModels, path string) *Sessions {
	t.Helper()
	st, err := openStore(path)
	if err != nil {
		t.Fatal(err)
	}
	s, err := newSessions(models, st, testModel, filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	s.cleanup = func() { st.close() }
	t.Cleanup(func() {
		s.Close()
		for _, sum := range s.List() {
			os.Remove((&Conversation{id: sum.ID}).ScratchDir())
		}
	})
	return s
}

// waitIdle waits for c's replies, and returns its state.
func waitIdle(t *testing.T, c *Conversation, messages int) Snapshot {
	t.Helper()
	timeout := time.After(10 * time.Second)
	for {
		s := c.Snapshot()
		if !s.Pumping && len(s.Messages) >= messages {
			return s
		}
		select {
		case <-s.Changed:
		case <-timeout:
			t.Fatalf("timed out waiting for %d messages: %+v", messages, s)
		}
	}
}

func TestSessionsSaved(t *testing.T) {
	path := filepath.Join(t.TempDir(), "dir", "test.db")
	png, err := os.ReadFile(shapes)
	if err != nil {
		t.Fatal(err)
	}
	// Arguments that aren't JSON are what the model wrote, all the same.
	call := llm.ToolCall{ID: "c1", Name: "httprequest", Arguments: []byte(`{"url":`)}
	replies := []llm.Message{
		{Role: llm.Assistant, Thinking: "Hmm.", Content: "Fetching.", ToolCalls: []llm.ToolCall{call}},
		{Role: llm.Assistant, Content: "Done."},
		{Role: llm.Assistant, Content: "Later."},
	}
	s := testSessions(t, &fakeModels{chatter: &scriptedChatter{replies: replies}, tools: []Tool{echoTool{}}}, path)
	c := s.New()
	if _, err := uuid.Parse(c.id); err != nil {
		t.Errorf("ID %q: %v", c.id, err)
	}
	if again := s.New(); again != c {
		t.Error("New made another conversation, though nothing has been done with the last one")
	}
	if err := c.SetSystem("Be brief."); err != nil {
		t.Fatal(err)
	}
	if s.New() == c {
		t.Error("New returned a conversation whose system prompt has been edited")
	}
	if got, want := c.ScratchDir(), "/tmp/coxswain-"+c.id; got != want {
		t.Errorf("scratch directory %q, want %q", got, want)
	}
	if err := s.Send(c, "What's this?", png); err != nil {
		t.Fatal(err)
	}
	before := waitIdle(t, c, 4)
	if st, err := os.Stat(c.ScratchDir()); err != nil || !st.IsDir() || st.Mode().Perm() != 0o700 {
		t.Errorf("scratch directory: %v %v", st, err)
	}
	if before.SaveErr != nil {
		t.Fatal(before.SaveErr)
	}
	if err := s.SetModel(context.Background(), c, ModelRef{backendOllama, "big:70b"}); err != nil {
		t.Fatal(err)
	}
	s.Close()

	// The next run has it, but not the conversation without messages.
	chatter := &scriptedChatter{replies: replies[2:]}
	s = testSessions(t, &fakeModels{chatter: chatter}, path)
	list := s.List()
	if len(list) != 1 || list[0].ID != c.id || list[0].Title != "What's this?" {
		t.Fatalf("list %+v", list)
	}
	c2, err := s.Get(c.id)
	if err != nil {
		t.Fatal(err)
	}
	after := c2.Snapshot()
	if !reflect.DeepEqual(after.Messages, before.Messages) {
		t.Errorf("messages\n%+v\nwant\n%+v", after.Messages, before.Messages)
	}
	if after.System != "Be brief." || !after.Started || after.Model != (ModelRef{backendOllama, "big:70b"}) {
		t.Errorf("state %+v", after)
	}
	if !bytes.Equal(after.Messages[0].Images[0], png) {
		t.Error("the image is different")
	}
	// And it goes on, with everything before.
	if err := s.Send(c2, "And later?"); err != nil {
		t.Fatal(err)
	}
	waitIdle(t, c2, 6)
	got := chatter.requests[0].Messages
	if len(got) != 6 || got[0].Role != llm.System || got[0].Content != "Be brief." || got[5].Content != "And later?" {
		t.Errorf("request %+v", got)
	}
	if _, err := s.Get("nope"); err != errNoConversation {
		t.Errorf("Get of no conversation: %v", err)
	}
	s.Close()

	// The values are JSON, a message to each.
	db, err := bbolt.Open(path, 0o600, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	db.View(func(tx *bbolt.Tx) error {
		n := 0
		tx.Bucket(messagesBucket).Bucket([]byte(c.id)).ForEach(func(k, v []byte) error {
			n++
			var m map[string]any
			if err := json.Unmarshal(v, &m); err != nil || m["role"] == "" {
				t.Errorf("message %x: %v", k, err)
			}
			return nil
		})
		if n != 6 {
			t.Errorf("%d messages saved, want 6", n)
		}
		return nil
	})
}

func TestStoreInUse(t *testing.T) {
	path := filepath.Join(t.TempDir(), "test.db")
	testSessions(t, &fakeModels{}, path)
	if _, err := openStore(path); err == nil || !strings.Contains(err.Error(), "another coxswain") {
		t.Errorf("opening a store in use: %v", err)
	}
}

func TestEmptySystemPrompt(t *testing.T) {
	chatter := &scriptedChatter{replies: make([]llm.Message, 1)}
	s := testSessions(t, &fakeModels{chatter: chatter}, filepath.Join(t.TempDir(), "db"))
	c := s.New()
	c.SetSystem(" \n")
	s.Send(c, "hi")
	waitIdle(t, c, 2)
	if got := chatter.requests[0].Messages; len(got) != 1 || got[0].Role != llm.User {
		t.Errorf("request %+v, want no system message", got)
	}
}

func TestParseModelRef(t *testing.T) {
	dir := t.TempDir()
	for s, want := range map[string]ModelRef{
		"hf:Qwen/Qwen3-4B":        {backendLocal, "hf:Qwen/Qwen3-4B"},
		"ollama:gemma4:12b":       {backendLocal, "ollama:gemma4:12b"},
		" gemma4:12b ":            {backendOllama, "gemma4:12b"},
		"ollama gemma4:12b":       {backendOllama, "gemma4:12b"},
		"local Qwen/Qwen3-4B":     {backendLocal, "hf:Qwen/Qwen3-4B"},
		"local ollama:gemma4:12b": {backendLocal, "ollama:gemma4:12b"},
		"local " + dir:            {backendLocal, dir},
		"ollama":                  {},
		"a b":                     {},
		"":                        {},
	} {
		got, err := ParseModelRef(s, backendOllama)
		if got != want || (err == nil) != (want != ModelRef{}) {
			t.Errorf("ParseModelRef(%q) = %+v, %v", s, got, err)
		}
	}
}

func TestDefaultModel(t *testing.T) {
	for args, want := range map[string]ModelRef{
		"":                                  {backendLocal, "hf:Qwen/Qwen3-4B"},
		"-model Qwen/Qwen3-8B":              {backendLocal, "hf:Qwen/Qwen3-8B"},
		"-model ollama:gemma4:12b":          {backendLocal, "ollama:gemma4:12b"},
		"-backend ollama":                   {backendOllama, "gemma4:12b"},
		"-backend ollama -model qwen3:0.6b": {backendOllama, "qwen3:0.6b"},
	} {
		var c modelFlags
		f := flag.NewFlagSet("", flag.ContinueOnError)
		c.SetFlags(f)
		if err := f.Parse(strings.Fields(args)); err != nil {
			t.Fatal(err)
		}
		if got, err := c.ref(); got != want || err != nil {
			t.Errorf("%q: %v, %v, want %v", args, got, err, want)
		}
	}
}
