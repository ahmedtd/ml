package llm

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

// Tokens of the fake format: bytes are themselves, and these are special.
const (
	tokStop = 256 + iota
	tokThinkStart
	tokThinkEnd
	tokReply // where the reply starts in a prompt
	tokCallStart
	tokCallEnd
	tokImage // where an image goes in a prompt
	tokSoft  // an image's tokens, between tokCallStart and tokCallEnd
	numTokens
)

var specials = map[string]int{
	"<stop>": tokStop, "<think>": tokThinkStart, "</think>": tokThinkEnd, "<reply>": tokReply,
	"<call>": tokCallStart, "</call>": tokCallEnd, "<img>": tokImage,
}

type byteTokenizer struct{}

func (byteTokenizer) Encode(text string) []int {
	var ids []int
	for text != "" {
		special := false
		for s, id := range specials {
			if rest, ok := strings.CutPrefix(text, s); ok {
				ids, text, special = append(ids, id), rest, true
				break
			}
		}
		if !special {
			ids, text = append(ids, int(text[0])), text[1:]
		}
	}
	return ids
}

func (byteTokenizer) Decode(tokens []int) []byte {
	var out []byte
	for _, id := range tokens {
		if id < 256 {
			out = append(out, byte(id))
			continue
		}
		for s, sid := range specials {
			if sid == id {
				out = append(out, s...)
			}
		}
	}
	return out
}

func renderFake(msgs []Message, tools []ToolSpec, think bool) (string, error) {
	var b strings.Builder
	for _, t := range tools {
		b.WriteString("tool:" + t.Name + "\n")
	}
	for _, m := range msgs {
		b.WriteString(string(m.Role) + ":" + m.Content)
		for _, tc := range m.ToolCalls {
			b.WriteString("<call>" + tc.Name + " " + string(tc.Arguments) + "</call>")
		}
		b.WriteString("\n")
	}
	if !think {
		b.WriteString("<think></think>")
	}
	b.WriteString("<reply>")
	return b.String(), nil
}

var fakeFormat = Format{
	Tokenizer:   byteTokenizer{},
	Render:      renderFake,
	Stop:        []int{tokStop},
	ThinkStart:  tokThinkStart,
	ThinkEnd:    tokThinkEnd,
	ThinkHeader: "hdr\n",
}

// toolFormat is fakeFormat with tool calls: <call>name args</call>.
var toolFormat = func() Format {
	f := fakeFormat
	f.Tools = &ToolFormat{
		Start: tokCallStart,
		End:   tokCallEnd,
		Parse: func(text string, _ []ToolSpec) (ToolCall, error) {
			name, args, ok := strings.Cut(text, " ")
			if !ok || !jsontext.Value(args).IsValid() {
				return ToolCall{}, errors.New("bad call")
			}
			return ToolCall{Name: name, Arguments: jsontext.Value(args)}, nil
		},
	}
	return f
}()

// fakeModel replies with reply (then tokStop) after the last tokReply in its
// context, whatever came before.
type fakeModel struct {
	context  []int
	reply    []int
	max      int
	appended int // tokens run through the model
	// prompt, if not 0, is where the reply starts in the context, rather
	// than after the last tokReply.
	prompt int
}

func (m *fakeModel) Append(tokens []int) ([]float32, error) {
	if len(m.context)+len(tokens) > m.max {
		return nil, errors.New("too many tokens")
	}
	m.context = append(m.context, tokens...)
	m.appended += len(tokens)
	k := len(m.context)
	for k > 0 && m.context[k-1] != tokReply {
		k--
	}
	k = len(m.context) - k
	if m.prompt != 0 {
		k = len(m.context) - m.prompt
	}
	next := tokStop
	if k < len(m.reply) {
		next = m.reply[k]
	}
	logits := make([]float32, numTokens)
	logits[next] = 1
	return logits, nil
}

func (m *fakeModel) Truncate(n int)  { m.context = m.context[:n] }
func (m *fakeModel) Len() int        { return len(m.context) }
func (m *fakeModel) MaxContext() int { return m.max }

// collect runs a request, gathering its deltas.
func collect(t *testing.T, c *ChatModel, req *ChatRequest) (*ChatResponse, []Delta) {
	t.Helper()
	updates := make(chan Delta)
	var deltas []Delta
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
	return resp, deltas
}

func TestChatModelThinking(t *testing.T) {
	// "é" is two tokens, which mustn't be sent apart.
	reply := slices.Concat([]int{tokThinkStart}, fakeFormat.Tokenizer.Encode("hdr\n  Let me see. \n"),
		[]int{tokThinkEnd}, fakeFormat.Tokenizer.Encode("\n\nCafé time.  \n"))
	m := &fakeModel{reply: reply, max: 1000}
	c := NewChatModel(m, fakeFormat)
	resp, deltas := collect(t, c, &ChatRequest{Messages: []Message{{Role: User, Content: "hi"}}, Think: true})

	var thinking, content strings.Builder
	for _, d := range deltas {
		if (d.Thinking == "") == (d.Content == "") {
			t.Errorf("delta %+v isn't one of thinking or content", d)
		}
		if !utf8.ValidString(d.Thinking + d.Content) {
			t.Errorf("delta %+v isn't valid UTF-8", d)
		}
		thinking.WriteString(d.Thinking)
		content.WriteString(d.Content)
	}
	want := Message{Role: Assistant, Thinking: "Let me see.", Content: "Café time."}
	if !reflect.DeepEqual(resp.Message, want) {
		t.Errorf("message %+v, want %+v", resp.Message, want)
	}
	if thinking.String() != want.Thinking || content.String() != want.Content {
		t.Errorf("deltas add up to %q, %q; want %q, %q", thinking.String(), content.String(), want.Thinking, want.Content)
	}
	if resp.DoneReason != DoneStop || resp.ReplyTokens != len(reply) {
		t.Errorf("done %q after %d tokens, want %q after %d", resp.DoneReason, resp.ReplyTokens, DoneStop, len(reply))
	}
}

func TestChatModelReusesContext(t *testing.T) {
	reply := fakeFormat.Tokenizer.Encode("Hello!")
	m := &fakeModel{reply: reply, max: 1000}
	c := NewChatModel(m, fakeFormat)
	msgs := []Message{{Role: System, Content: "be nice"}, {Role: User, Content: "hi"}}
	resp, _ := collect(t, c, &ChatRequest{Messages: msgs})
	if resp.PromptEvaluated != resp.PromptTokens {
		t.Errorf("first request evaluated %d of %d prompt tokens", resp.PromptEvaluated, resp.PromptTokens)
	}

	// The next chat has the first in common up to the reply, which is
	// written differently in the chat than it was generated.
	first, _ := renderFake(msgs, nil, false)
	common := len(fakeFormat.Tokenizer.Encode(strings.TrimSuffix(first, "<think></think><reply>")))
	msgs = append(msgs, resp.Message, Message{Role: User, Content: "bye"})
	m.appended = 0
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if want := resp.PromptTokens - common; resp.PromptEvaluated != want {
		t.Errorf("second request evaluated %d of %d prompt tokens, want %d", resp.PromptEvaluated, resp.PromptTokens, want)
	}
	if want := resp.PromptEvaluated + resp.ReplyTokens; m.appended != want {
		t.Errorf("model ran %d tokens, want %d", m.appended, want)
	}

	// The same chat again runs only its last token.
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if resp.PromptEvaluated != 1 {
		t.Errorf("repeated request evaluated %d prompt tokens, want 1", resp.PromptEvaluated)
	}
	if resp.Message.Content != "Hello!" {
		t.Errorf("reply %q", resp.Message.Content)
	}
}

func TestChatModelLimits(t *testing.T) {
	msgs := []Message{{Role: User, Content: "hi"}}
	prompt, _ := renderFake(msgs, nil, false)
	n := len(fakeFormat.Tokenizer.Encode(prompt))
	reply := fakeFormat.Tokenizer.Encode("a long reply")

	c := NewChatModel(&fakeModel{reply: reply, max: 1000}, fakeFormat)
	resp, _ := collect(t, c, &ChatRequest{Messages: msgs, MaxTokens: 3})
	if resp.DoneReason != DoneLength || resp.Message.Content != "a l" {
		t.Errorf("with MaxTokens 3: %q, %q", resp.DoneReason, resp.Message.Content)
	}

	c = NewChatModel(&fakeModel{reply: reply, max: n + 2}, fakeFormat)
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if resp.DoneReason != DoneContext || resp.Message.Content != "a l" {
		t.Errorf("with room for 2 more tokens: %q, %q", resp.DoneReason, resp.Message.Content)
	}

	c = NewChatModel(&fakeModel{reply: reply, max: n - 1}, fakeFormat)
	if _, err := c.Chat(context.Background(), &ChatRequest{Messages: msgs}, nil); !errors.Is(err, ErrContextFull) {
		t.Errorf("with too long a prompt: %v, want ErrContextFull", err)
	}
}

func TestChatModelRejectsTools(t *testing.T) {
	if NewChatModel(&fakeModel{max: 1000}, fakeFormat).CanCallTools() {
		t.Error("CanCallTools is true without Format.Tools")
	}
	c := NewChatModel(&fakeModel{max: 1000}, fakeFormat)
	for name, req := range map[string]*ChatRequest{
		"tools":      {Messages: []Message{{Role: User, Content: "hi"}}, Tools: []ToolSpec{{Name: "t"}}},
		"tool call":  {Messages: []Message{{Role: User, Content: "hi"}, {Role: Assistant, ToolCalls: []ToolCall{{Name: "t"}}}}},
		"tool reply": {Messages: []Message{{Role: User, Content: "hi"}, {Role: Tool, Content: "out"}}},
	} {
		updates := make(chan Delta)
		if _, err := c.Chat(context.Background(), req, updates); !errors.Is(err, ErrToolsUnsupported) {
			t.Errorf("with %s: %v, want ErrToolsUnsupported", name, err)
		}
		if _, ok := <-updates; ok {
			t.Errorf("with %s: updates wasn't closed", name)
		}
	}
}

func TestChatModelCancel(t *testing.T) {
	m := &fakeModel{reply: fakeFormat.Tokenizer.Encode("never read"), max: 1000}
	c := NewChatModel(m, fakeFormat)
	ctx, cancel := context.WithCancel(context.Background())
	updates := make(chan Delta)
	errs := make(chan error)
	go func() {
		_, err := c.Chat(ctx, &ChatRequest{Messages: []Message{{Role: User, Content: "hi"}}}, updates)
		errs <- err
	}()
	if d := <-updates; d.Content != "n" {
		t.Errorf("first delta %+v", d)
	}
	cancel()
	if err := <-errs; !errors.Is(err, context.Canceled) {
		t.Errorf("Chat returned %v, want context.Canceled", err)
	}
	if _, ok := <-updates; ok {
		t.Error("updates wasn't closed")
	}
}

func TestChatModelToolCalls(t *testing.T) {
	msgs := []Message{{Role: User, Content: "hi"}}
	tools := []ToolSpec{{Name: "get"}}
	for _, tc := range []struct {
		name, reply string
		content     string
		calls       []ToolCall
		deltas      string // the deltas' content
	}{
		{
			name:    "two calls",
			reply:   "Let me look.\n<call>get {\"u\":1}</call>\n<call>put []</call><stop>",
			content: "Let me look.",
			calls: []ToolCall{
				{ID: "call_0", Name: "get", Arguments: jsontext.Value(`{"u":1}`)},
				{ID: "call_1", Name: "put", Arguments: jsontext.Value(`[]`)},
			},
		},
		{
			name:    "unparsable",
			reply:   "Hm <call>get {</call> ok<stop>",
			content: "Hm <call>get {</call> ok",
		},
		{
			name:    "unfinished",
			reply:   "Hm\n<call>get {",
			content: "Hm\n<call>get {",
		},
	} {
		c := NewChatModel(&fakeModel{reply: toolFormat.Tokenizer.Encode(tc.reply), max: 1000}, toolFormat)
		resp, deltas := collect(t, c, &ChatRequest{Messages: msgs, Tools: tools})
		if resp.Message.Content != tc.content || !reflect.DeepEqual(resp.Message.ToolCalls, tc.calls) {
			t.Errorf("%s: content %q, calls %+v; want %q, %+v", tc.name, resp.Message.Content, resp.Message.ToolCalls, tc.content, tc.calls)
		}
		var content strings.Builder
		for _, d := range deltas {
			content.WriteString(d.Content)
		}
		if content.String() != tc.content {
			t.Errorf("%s: deltas add up to %q, want %q", tc.name, content.String(), tc.content)
		}
	}
}

func TestChatModelToolRoundTrip(t *testing.T) {
	// The tools are rendered, and so are the reply's calls and their
	// results in the next request.
	m := &fakeModel{reply: toolFormat.Tokenizer.Encode("<call>get {}</call><stop>"), max: 1000}
	c := NewChatModel(m, toolFormat)
	if !c.CanCallTools() {
		t.Fatal("CanCallTools is false")
	}
	msgs := []Message{{Role: User, Content: "hi"}}
	resp, _ := collect(t, c, &ChatRequest{Messages: msgs, Tools: []ToolSpec{{Name: "get"}}})
	msgs = append(msgs, resp.Message, Message{Role: Tool, ToolCallID: "call_0", ToolName: "get", Content: "out"})
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs, Tools: []ToolSpec{{Name: "get"}}})
	if len(resp.Message.ToolCalls) != 1 {
		t.Errorf("second reply: %+v", resp.Message)
	}
	want := "tool:get\nuser:hi\nassistant:<call>get {}</call>\ntool:out\n<think></think><reply>"
	if got := string(toolFormat.Tokenizer.Decode(m.context)); !strings.HasPrefix(got, want) {
		t.Errorf("second prompt %q, want %q", got, want)
	}
}

func TestChatModelStartsInThought(t *testing.T) {
	// The prompt leaves the reply in a thought, with all of its header or
	// part of it.
	for _, end := range []string{"<think>hdr\n", "<think>h", "<think>"} {
		f := fakeFormat
		prompt := "<think>old</think>user:hi\n" + end
		f.Render = func(msgs []Message, tools []ToolSpec, think bool) (string, error) {
			return prompt, nil
		}
		reply := strings.TrimPrefix("hdr\n", strings.TrimPrefix(end, "<think>")) + "Hmm.</think>Yes.<stop>"
		m := &fakeModel{reply: f.Tokenizer.Encode(reply), max: 1000, prompt: len(f.Tokenizer.Encode(prompt))}
		c := NewChatModel(m, f)
		resp, _ := collect(t, c, &ChatRequest{Messages: []Message{{Role: User, Content: "hi"}}})
		if resp.Message.Thinking != "Hmm." || resp.Message.Content != "Yes." {
			t.Errorf("prompt ending %q: thinking %q, content %q; want %q, %q", end, resp.Message.Thinking, resp.Message.Content, "Hmm.", "Yes.")
		}
	}
}

// fakeImage stands for an image with n tokens.
type fakeImage struct {
	n    int
	data string
}

func (f fakeImage) Tokens() []int {
	return slices.Concat([]int{tokCallStart}, slices.Repeat([]int{tokSoft}, f.n), []int{tokCallEnd})
}

// visionModel is a fakeModel that sees images whose files are their sizes
// in tokens, and records what it's given.
type visionModel struct {
	fakeModel
	prepared int
	given    []string // the images given to AppendImages, by data
}

func (m *visionModel) PrepareImage(img Image) (PreparedImage, error) {
	m.prepared++
	n := 0
	for _, c := range string(img) {
		if c < '0' || c > '9' {
			return nil, errors.New("not an image")
		}
		n = 10*n + int(c-'0')
	}
	return fakeImage{n: n, data: string(img)}, nil
}

func (m *visionModel) AppendImages(tokens []int, images []PreparedImage) ([]float32, error) {
	runs := 0
	for i, t := range tokens {
		if t == tokSoft && (i == 0 || tokens[i-1] != tokSoft) {
			runs++
		}
	}
	if runs != len(images) {
		return nil, fmt.Errorf("%d runs of image tokens, but %d images", runs, len(images))
	}
	for _, img := range images {
		m.given = append(m.given, img.(fakeImage).data)
	}
	return m.Append(tokens)
}

func renderImages(msgs []Message, tools []ToolSpec, think bool) (string, error) {
	var b strings.Builder
	for _, m := range msgs {
		b.WriteString(string(m.Role) + ":" + strings.Repeat("<img>", len(m.Images)) + m.Content + "\n")
	}
	b.WriteString("<think></think><reply>")
	return b.String(), nil
}

func TestChatModelImages(t *testing.T) {
	format := fakeFormat
	format.Render, format.ImageToken = renderImages, tokImage
	m := &visionModel{fakeModel: fakeModel{reply: format.Tokenizer.Encode("ok"), max: 1000}}
	c := NewChatModel(m, format)
	if !c.CanSeeImages() || NewChatModel(m, fakeFormat).CanSeeImages() || NewChatModel(&m.fakeModel, format).CanSeeImages() {
		t.Error("CanSeeImages is wrong")
	}

	msgs := []Message{{Role: User, Content: "look", Images: []Image{Image("3"), Image("3")}}}
	resp, _ := collect(t, c, &ChatRequest{Messages: msgs})
	if resp.Message.Content != "ok" {
		t.Errorf("reply %q", resp.Message.Content)
	}
	// Each image is its tokens in the prompt; the same file is prepared once.
	want := format.Tokenizer.Encode("user:")
	for range 2 {
		want = append(want, fakeImage{n: 3}.Tokens()...)
	}
	want = append(want, format.Tokenizer.Encode("look\n<think></think><reply>")...)
	if got := m.context[:len(want)]; !slices.Equal(got, want) {
		t.Errorf("context %v, want %v", got, want)
	}
	if m.prepared != 1 || !slices.Equal(m.given, []string{"3", "3"}) {
		t.Errorf("prepared %d images and was given %q, want 1 and [3 3]", m.prepared, m.given)
	}

	// The next chat runs only what's new, preparing no image again.
	msgs = append(msgs, resp.Message, Message{Role: User, Content: "and", Images: []Image{Image("2")}})
	m.given = nil
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if m.prepared != 2 || !slices.Equal(m.given, []string{"2"}) {
		t.Errorf("prepared %d images and was given %q, want 2 and [2]", m.prepared, m.given)
	}

	// A different image in the same place, with as many tokens, is run
	// again, from its start.
	msgs[0].Images[1] = Image("03")
	m.given = nil
	before := len(format.Tokenizer.Encode("user:")) + len(fakeImage{n: 3}.Tokens())
	resp, _ = collect(t, c, &ChatRequest{Messages: msgs})
	if want := resp.PromptTokens - before; resp.PromptEvaluated != want {
		t.Errorf("evaluated %d prompt tokens, want %d", resp.PromptEvaluated, want)
	}
	if !slices.Equal(m.given, []string{"03", "2"}) {
		t.Errorf("given %q, want [03 2]", m.given)
	}

	// A prompt that ends in an image is resumed from the image's start,
	// not inside it.
	m.given = nil
	short := []Message{msgs[0]}
	cc := c.contexts[0]
	cc.tokens, cc.images = cc.tokens[:before+2], cc.images[:before+2]
	m.Truncate(before + 2)
	collect(t, c, &ChatRequest{Messages: short})
	if !slices.Equal(m.given, []string{"03"}) {
		t.Errorf("given %q, want [03]", m.given)
	}

	for _, tc := range []struct {
		name   string
		format Format
		model  Model
		msgs   []Message
		err    string
	}{
		{"no vision format", fakeFormat, &visionModel{fakeModel: fakeModel{max: 1000}}, msgs, ErrImagesUnsupported.Error()},
		{"no vision model", format, &fakeModel{max: 1000}, msgs, ErrImagesUnsupported.Error()},
		{"bad image", format, &visionModel{fakeModel: fakeModel{max: 1000}},
			[]Message{{Role: User, Images: []Image{Image("x")}}}, "not an image"},
		{"stray image token", format, &visionModel{fakeModel: fakeModel{max: 1000}},
			[]Message{{Role: User, Content: "<img>"}}, "more image tokens"},
	} {
		_, err := NewChatModel(tc.model, tc.format).Chat(context.Background(), &ChatRequest{Messages: tc.msgs}, nil)
		if err == nil || !strings.Contains(err.Error(), tc.err) {
			t.Errorf("%s: error %v, want %q", tc.name, err, tc.err)
		}
	}
}
