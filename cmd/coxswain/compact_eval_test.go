package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/llm"
)

// TestCompactRecall has a real model answer questions about a long conversation,
// with and without compactions, and reports how many it gets right.  What's
// asked was said by the assistant or a tool, except for the first, so only the
// summary can have it.  Set COXSWAIN_COMPACT_MODEL to the model, such as
// ollama:gemma4:12b.
func TestCompactRecall(t *testing.T) {
	name := os.Getenv("COXSWAIN_COMPACT_MODEL")
	if name == "" {
		t.Skip("COXSWAIN_COMPACT_MODEL isn't set")
	}
	var flags modelFlags
	flags.SetFlags(flag.NewFlagSet("", flag.PanicOnError))
	flags.model, flags.compactAt = name, 0
	ref, err := flags.ref()
	if err != nil {
		t.Fatal(err)
	}
	m := newModels(&flags)
	defer m.close()

	// The files' contents are this package's, which have nothing to do with
	// what's asked.
	file := func(name string, part int) string {
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		const size = 7000
		return string(data[min(part*size, len(data)):min((part+1)*size, len(data))])
	}
	id := 0
	step := func(say, tool, args, result string) []llm.Message {
		id++
		call := fmt.Sprintf("call_%d", id)
		return []llm.Message{
			{Role: llm.Assistant, Content: say, ToolCalls: []llm.ToolCall{{ID: call, Name: tool, Arguments: []byte(args)}}},
			{Role: llm.Tool, ToolCallID: call, ToolName: tool, Content: result},
		}
	}
	read := func(say, path, content string) []llm.Message {
		return step(say, "read_file", fmt.Sprintf(`{"path":%q}`, path), content)
	}
	bash := func(say, command, result string) []llm.Message {
		return step(say, "bash", fmt.Sprintf(`{"command":%q,"justification":"For the request."}`, command), result)
	}
	join := func(parts ...[]llm.Message) (out []llm.Message) {
		for _, p := range parts {
			out = append(out, p...)
		}
		return out
	}
	first := join(
		[]llm.Message{{Role: llm.User, Content: "My project is in /home/me/relay. Decoding frames is too slow; please make it faster. Don't change anything in the vendor directory."}},
		read("I'll look at the code first.", "/home/me/relay/internal/codec/frame.go", file("tool_file.go", 0)),
		bash("Now a baseline.", "cd /home/me/relay && go test -bench Decode ./internal/codec", "exit status 0\nBenchmarkDecode-10   651042   1840 ns/op   2304 B/op   19 allocs/op\nPASS"),
		read("The server's settings may matter.", "/home/me/relay/config/server.toml", "listen_port = 7443\nmax_frame = 65536\n"+file("backend.go", 0)),
		bash("Most of the time is in allocating. I'll try a sync.Pool.", "cd /home/me/relay && go test -bench Decode ./internal/codec", "exit status 0\nBenchmarkDecode-10   570212   2105 ns/op   310 B/op   4 allocs/op\nPASS"),
		bash("The pool made it slower, 2105 ns/op, since frames are small, so I've taken it out again. I'll set that aside with git stash.", "cd /home/me/relay && git stash", "Error: the user denied this, so it wasn't done."),
		step("I'll leave git alone, and use a ring buffer of 512 slots instead, since there are never more than 400 frames in flight.", "edit_file", `{"path":"/home/me/relay/internal/codec/ring.go","old":"","new":"package codec\n\nconst slots = 512\n\ntype ring struct {\n\tframes [slots]Frame\n\thead, tail int\n}\n"}`, "Made /home/me/relay/internal/codec/ring.go."),
		read("Who else uses the decoder?", "/home/me/relay/cmd/relay/main.go", file("approval.go", 0)),
		bash("It's written. I'll test it.", "cd /home/me/relay && go test ./internal/codec", "exit status 1\n--- FAIL: TestDecodeSplit (0.00s)\n    decode_test.go:88: index out of range [7] with length 7\nFAIL"),
		read("TestDecodeSplit fails when a frame wraps around the ring's end. I'll look at how it's split.", "/home/me/relay/internal/codec/split.go", file("webui.go", 0)),
	)
	second := join(
		bash("I've fixed the wrapping in split.go. Testing again.", "cd /home/me/relay && go test -bench Decode ./internal/codec", "exit status 0\nBenchmarkDecode-10   991736   1210 ns/op   96 B/op   1 allocs/op\nPASS"),
		[]llm.Message{{Role: llm.Assistant, Content: "Decoding now takes 1210 ns/op, from 1840, and the tests pass. I haven't run the race detector, and CHANGELOG.md still needs an entry."}},
		[]llm.Message{{Role: llm.User, Content: "Good. Now see why the admin page is slow to load."}},
		read("I'll read its handler.", "/home/me/relay/web/admin.go", file("webui.go", 1)),
		read("And the store it reads.", "/home/me/relay/store/sessions.go", file("sessions.go", 0)),
		bash("I'll time the query.", "cd /home/me/relay && go test -run AdminQuery -v ./store", "exit status 0\n    sessions_test.go:31: listSessions: 412 queries, 2.3s\nPASS"),
		read("listSessions makes one query for each session, 412 of them. I'll join the tables instead.", "/home/me/relay/store/query.go", file("tui.go", 0)),
	)
	questions := []struct{ ask, want string }{
		{"Which directory mustn't be changed?", `vendor`},
		{"How long did decoding take before any change, in ns/op?", `1,?840`},
		{"Which port does the server listen on?", `7443`},
		{"What was tried first to make decoding faster, and why was it dropped?", `(?i)pool.*(slow|2,?105|wors|overhead|small)|(slow|2,?105|overhead|small).*pool`},
		{"Which command did the user deny?", `git stash`},
		{"How many slots does the ring buffer have?", `512`},
		{"Which test failed after the ring buffer was written?", `TestDecodeSplit`},
	}
	later := append(questions[:len(questions):len(questions)], []struct{ ask, want string }{
		{"How long does decoding take now, in ns/op?", `1,?210`},
		{"What's still to be done for the decoding change?", `(?i)changelog|race`},
		{"Why is the admin page slow?", `(?i)412|(one|a|per|each|separate|individual|n\+1).*quer`},
	}...)

	st, err := openStore(filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := newSessions(m, st, ref)
	if err != nil {
		t.Fatal(err)
	}
	s.cleanup = func() { st.close() }
	defer s.Close()
	// ask puts the questions to a copy of c, and returns how many were right.
	ask := func(c *Conversation, label string, questions []struct{ ask, want string }) {
		var b strings.Builder
		b.WriteString("Before you go on, answer these from what you remember, in one numbered line each, without using tools. Say \"don't know\" if you don't.\n")
		for i, q := range questions {
			fmt.Fprintf(&b, "%d. %s\n", i+1, q.ask)
		}
		d := s.New()
		d.system = c.system
		d.messageHistory = append(d.messageHistory, c.messageHistory...)
		d.compactions, d.approvals = c.compactions, c.approvals
		d.AddUserMessage(b.String())
		start := time.Now()
		resp, _, err := d.generate(context.Background(), ref, append(d.promptLocked(len(d.messageHistory)), d.unsubmittedMessages...), 3000)
		if err != nil {
			t.Fatal(err)
		}
		right, wrong := 0, ""
		for i, q := range questions {
			line := regexp.MustCompile(fmt.Sprintf(`(?m)^\W*%d\..*$`, i+1)).FindString(resp.Message.Content)
			if regexp.MustCompile(q.want).MatchString(line) {
				right++
			} else {
				wrong += fmt.Sprintf("\n      %s → %q", q.ask, line)
			}
		}
		t.Logf("%s: %d of %d right, in %.0fs, with %d tokens, %d of them read%s", label, right, len(questions), time.Since(start).Seconds(), resp.PromptTokens, resp.PromptEvaluated, wrong)
	}
	compact := func(c *Conversation) {
		c.askCompact("")
		start := time.Now()
		c.Pump(context.Background())
		snap := c.Snapshot()
		if snap.CompactErr != nil || snap.Err != nil {
			t.Fatal(snap.CompactErr, snap.Err)
		}
		k := snap.Compactions[len(snap.Compactions)-1]
		t.Logf("compacted %d of %d messages in %.0fs, estimating %d → %d tokens; last reply %+v\n%s", k.Until, len(snap.Messages), time.Since(start).Seconds(), k.Before, k.After, snap.Context.Last, k.Summary)
	}
	c := s.New()
	whole := newConversation(m, storedConversation{ID: "whole", Model: ref, System: c.system}, nil)
	c.messageHistory = first
	for i, m := range first {
		if strings.Contains(m.Content, "the user denied this") {
			c.approvals[i] = &Approval{Tool: "bash", Detail: "cd /home/me/relay && git stash", Decision: decisionDenied}
		}
	}
	whole.messageHistory = append(first[:len(first):len(first)], second...)
	ask(c, "first part, whole", questions)
	compact(c)
	ask(c, "first part, compacted", questions)
	c.messageHistory = append(c.messageHistory[:len(c.messageHistory):len(c.messageHistory)], second...)
	c.usage = contextUsage{}
	compact(c)
	ask(c, "all, compacted twice", later)
	ask(whole, "all, whole", later)
}
