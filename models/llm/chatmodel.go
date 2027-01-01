package llm

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

// Model is a language model that holds one context, a sequence of tokens.
type Model interface {
	// Append adds tokens to the context, and returns the logits of the
	// token that follows them.
	Append(tokens []int) ([]float32, error)
	// Truncate drops the context after its first n tokens.
	Truncate(n int)
	// Len returns the number of tokens in the context.
	Len() int
	// MaxContext returns the most tokens that the context can hold.
	MaxContext() int
}

// Context is one context of a MultiModel.
type Context interface {
	Model
	// Close frees the context.
	Close()
}

// MultiModel is a Model that can hold other contexts besides its own, which
// share its weights.
type MultiModel interface {
	Model
	// NewContext returns a new context, which is empty.  If the model is a
	// VisionModel, so is it.
	NewContext() Context
}

// VisionModel is a Model that can see images: runs of tokens in its context
// stand for images, which it's given with them.
type VisionModel interface {
	Model
	// PrepareImage reads an image file, and returns it ready for
	// AppendImages.
	PrepareImage(img Image) (PreparedImage, error)
	// AppendImages is Append for tokens with images' tokens among them:
	// those of each of images, in order (see PreparedImage.Tokens).
	AppendImages(tokens []int, images []PreparedImage) ([]float32, error)
}

// PreparedImage is an image ready for a VisionModel.
type PreparedImage interface {
	// Tokens returns the tokens that stand for the image in the context.
	Tokens() []int
}

// Tokenizer converts between text and a model's tokens.
type Tokenizer interface {
	Encode(text string) []int
	Decode(tokens []int) []byte
}

// Format is how a model's chats are written: its chat template and the
// tokens that are special in replies.
type Format struct {
	Tokenizer Tokenizer
	// Render writes a chat as the model's chat template does, with the
	// tools that the model may call, followed by the start of the
	// assistant's reply. tools is empty if Tools is nil.
	Render func(msgs []Message, tools []ToolSpec, think bool) (string, error)
	// Stop are the tokens that end a reply.
	Stop []int
	// ThinkStart and ThinkEnd are the tokens around the model's reasoning
	// in a reply, and ThinkHeader is the text that follows ThinkStart
	// before the reasoning itself, if any.
	ThinkStart, ThinkEnd int
	ThinkHeader          string
	// Tools is how the model calls tools, or nil if it can't.
	Tools *ToolFormat
	// ImageToken is the token that Render writes for each image, in
	// place of the image's tokens (see PreparedImage), or 0 if the
	// model can't see images, which needs a VisionModel.
	ImageToken int
}

// ToolFormat is how a model writes its tool calls in a reply.
type ToolFormat struct {
	// Start and End are the tokens around each tool call.
	Start, End int
	// Parse reads a tool call from the text between Start and End, given
	// the tools of the request, whose Parameters may say how to read its
	// arguments. Its ID is left for ChatModel to choose.
	Parse func(text string, tools []ToolSpec) (ToolCall, error)
}

// ChatModel is a Chatter that runs a Model.
//
// It calls tools if its Format has Tools. A call that can't be parsed is
// left in the reply's Content, as the model wrote it, and so is one that
// the reply ends in the middle of. Calls are given IDs call_0, call_1, ...
// in each reply.
//
// Between requests, it keeps the tokens of the last chat and its reply in
// the model's context, so that the next request runs only the tokens after
// those that it has in common with them. With a MultiModel, it can keep
// several chats, each in a context: see SetMaxContexts. A chat that adds to the last one
// runs only what was added, and the end of the last reply (whose reasoning
// is dropped from the chat). An image's tokens are in common only with the
// same image's, and only if all of them are.
//
// It handles one request at a time. The model mustn't be used otherwise
// while the ChatModel is.
type ChatModel struct {
	model  Model
	format Format

	mu sync.Mutex
	// contexts are the chats that are kept, at most maxContexts of them, the
	// last one used last.  If model isn't a MultiModel, there's only ever
	// one, whose model it is.
	contexts    []*chatContext
	maxContexts int
	// prepared are the images of the last chat, by the hash of their
	// files.
	prepared map[uint64]PreparedImage
}

// chatContext is a chat that's kept in a model's context.
type chatContext struct {
	model Model
	// tokens are the tokens in the model's context, and images, for each,
	// the key of the image that it's part of (see withImages), or 0.
	tokens []int
	images []uint64
	// prompt is how many of the tokens were the last request's, the rest being
	// its reply.
	prompt int
	used   time.Time // when it was last used
}

var _ Chatter = (*ChatModel)(nil)

// NewChatModel returns a ChatModel for a model whose chats are written in
// format. It starts with a new context.
func NewChatModel(m Model, format Format) *ChatModel {
	m.Truncate(0)
	return &ChatModel{model: m, format: format, maxContexts: 1}
}

// CanCallTools reports whether the model can call tools.
func (c *ChatModel) CanCallTools() bool { return c.format.Tools != nil }

// CanSeeImages reports whether the model can see images (see Message.Images).
func (c *ChatModel) CanSeeImages() bool {
	_, ok := c.model.(VisionModel)
	return ok && c.format.ImageToken != 0
}

// MaxContext returns the most tokens that a chat can have.
func (c *ChatModel) MaxContext() int { return c.model.MaxContext() }

// SetMaxContexts sets how many chats are kept, from 1.  Each takes memory for
// its tokens.  It only makes a difference with a MultiModel.
func (c *ChatModel) SetMaxContexts(n int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.maxContexts = max(n, 1)
	c.evict(c.maxContexts)
}

// Trim keeps only the n chats that were used last, for now, to free memory.
func (c *ChatModel) Trim(n int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.evict(n)
}

// Reset empties the model's contexts, and frees those that can be.  It has to be
// called before closing a MultiModel.
func (c *ChatModel) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.evict(0)
}

// FreeIdle is Reset for the contexts that haven't been used since a time.  It
// returns how many there were.
func (c *ChatModel) FreeIdle(since time.Time) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := 0
	for n < len(c.contexts) && c.contexts[n].used.Before(since) {
		n++
	}
	c.evict(len(c.contexts) - n)
	return n
}

// evict frees the contexts that were used longest ago, to leave n.
func (c *ChatModel) evict(n int) {
	for len(c.contexts) > n {
		c.free(c.contexts[0])
	}
}

// free frees a context.
func (c *ChatModel) free(cc *chatContext) {
	if ctx, ok := cc.model.(Context); ok && cc.model != c.model {
		ctx.Close()
	} else {
		cc.model.Truncate(0)
	}
	c.contexts = slices.DeleteFunc(c.contexts, func(other *chatContext) bool { return other == cc })
}

// contextFor returns the context to run a prompt in, making it if need be, and
// how many of its tokens the prompt starts with.  It's then the last in
// contexts.
func (c *ChatModel) contextFor(prompt []int, images []uint64) (*chatContext, int) {
	// Choose what costs the fewest tokens to run, counting those of other
	// chats that would have to be run again, when those go on.  (A reply
	// isn't counted: its chat may go on without some of it.)
	var best *chatContext
	bestN, bestCost := 0, 0
	for _, cc := range c.contexts {
		n := cc.common(prompt, images)
		cost := len(prompt) - n + max(cc.prompt-n, 0)
		if best == nil || cost <= bestCost {
			best, bestN, bestCost = cc, n, cost
		}
	}
	mm, multi := c.model.(MultiModel)
	switch {
	case !multi:
		if best == nil {
			best = &chatContext{model: c.model}
			c.contexts = append(c.contexts, best)
		}
	case best == nil || len(c.contexts) < c.maxContexts && len(prompt) < bestCost:
		best, bestN = &chatContext{model: mm.NewContext()}, 0
		c.contexts = append(c.contexts, best)
	case len(c.contexts) > 1 && len(prompt)+c.contexts[0].prompt < bestCost:
		// Take the place of the one used longest ago.
		best, bestN = c.contexts[0], c.contexts[0].common(prompt, images)
	}
	c.contexts = append(slices.DeleteFunc(c.contexts, func(cc *chatContext) bool { return cc == best }), best)
	return best, bestN
}

// common returns how much of a prompt is at the start of the context, but at
// most all but its last token, which has to be run, for its logits.
func (cc *chatContext) common(prompt []int, images []uint64) int {
	n := 0
	for n < min(len(cc.tokens), len(prompt)-1) && cc.tokens[n] == prompt[n] && cc.images[n] == images[n] {
		n++
	}
	// Not in the middle of an image, which is run whole.
	for n > 0 && images[n] != 0 && images[n-1] == images[n] {
		n--
	}
	return n
}

// Chat implements Chatter. If ctx is cancelled during the reply, it returns
// the reply so far, as well as ctx's error. It can't call tools yet.
func (c *ChatModel) Chat(ctx context.Context, req *ChatRequest, updates chan<- Delta) (*ChatResponse, error) {
	if updates != nil {
		defer close(updates)
	}
	if c.format.Tools == nil && hasTools(req) {
		return nil, ErrToolsUnsupported
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	text, err := c.format.Render(req.Messages, req.Tools, req.Think)
	if err != nil {
		return nil, err
	}
	prompt, images, byKey, prepared, err := c.withImages(c.format.Tokenizer.Encode(text), req.Messages)
	if err != nil {
		return nil, err
	}
	if len(prompt) == 0 {
		return nil, fmt.Errorf("llm: empty prompt")
	}
	maxContext := c.model.MaxContext()
	if len(prompt) > maxContext {
		return nil, fmt.Errorf("%w (%d tokens, with room for %d)", ErrContextFull, len(prompt), maxContext)
	}

	// Keep what a context has in common with the prompt.
	cc, n := c.contextFor(prompt, images)
	resp := &ChatResponse{
		Message:         Message{Role: Assistant},
		PromptTokens:    len(prompt),
		PromptEvaluated: len(prompt) - n,
	}
	start := time.Now()
	cc.model.Truncate(n)
	cc.tokens, cc.images, cc.prompt = cc.tokens[:n], cc.images[:n], len(prompt)
	defer func() { cc.used = time.Now() }()
	var logits []float32
	if vm, ok := cc.model.(VisionModel); ok && c.format.ImageToken != 0 {
		var imgs []PreparedImage
		for i := n; i < len(prompt); i++ {
			if images[i] != 0 && (i == n || images[i-1] != images[i]) {
				imgs = append(imgs, byKey[images[i]])
			}
		}
		logits, err = vm.AppendImages(prompt[n:], imgs)
	} else {
		logits, err = cc.model.Append(prompt[n:])
	}
	if err != nil {
		// It may be out of memory.
		c.evict(0)
		return nil, err
	}
	cc.tokens, cc.images = append(cc.tokens, prompt[n:]...), append(cc.images, images[n:]...)
	c.prepared = prepared
	resp.PromptDuration = time.Since(start)

	start = time.Now()
	sampler := req.Sampler
	p := replyParser{format: &c.format, tools: req.Tools}
	p.startIn(prompt)
	send := func(d Delta) error {
		if d == (Delta{}) || updates == nil {
			return nil
		}
		select {
		case updates <- d:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	finish := func(reason DoneReason, err error) (*ChatResponse, error) {
		// A tool call that the reply ended in the middle of is left in
		// the content.
		if d := p.endCall(); err == nil {
			err = send(d)
		}
		if err == nil {
			// What was held back is space, which is trimmed, or part
			// of a character, which the reply was cut off in.
			err = send(Delta{Thinking: p.thinking.flush()})
		}
		if err == nil {
			err = send(Delta{Content: p.content.flush()})
		}
		resp.DoneReason = reason
		resp.Message.Thinking = p.thinking.text.String()
		resp.Message.Content = p.content.text.String()
		resp.Message.ToolCalls = p.calls
		resp.ReplyDuration = time.Since(start)
		return resp, err
	}
	for {
		if err := ctx.Err(); err != nil {
			return finish("", err)
		}
		id := sampler.SampleAfter(logits, cc.tokens)
		if c.isStop(id) {
			return finish(DoneStop, nil)
		}
		resp.ReplyTokens++
		if err := send(p.add(id)); err != nil {
			return finish("", err)
		}
		if resp.ReplyTokens == req.MaxTokens {
			return finish(DoneLength, nil)
		}
		if len(cc.tokens) == maxContext {
			return finish(DoneContext, nil)
		}
		if logits, err = cc.model.Append([]int{id}); err != nil {
			c.evict(0)
			return finish("", err)
		}
		cc.tokens, cc.images = append(cc.tokens, id), append(cc.images, 0)
	}
}

// withImages replaces the image tokens of a prompt with its messages'
// images' tokens.  It returns, for each token of the result, the key of the
// image it's part of, or 0: a hash of the image's file and its place in the
// chat, so that two images in a row have different keys.  And it returns the
// images, prepared, by key and by the hash of their files.
func (c *ChatModel) withImages(prompt []int, msgs []Message) (_ []int, keys []uint64, byKey, byHash map[uint64]PreparedImage, _ error) {
	var imgs []Image
	for _, m := range msgs {
		imgs = append(imgs, m.Images...)
	}
	vm, ok := c.model.(VisionModel)
	if len(imgs) > 0 && (!ok || c.format.ImageToken == 0) {
		return nil, nil, nil, nil, ErrImagesUnsupported
	}
	out := make([]int, 0, len(prompt))
	keys = make([]uint64, 0, len(prompt))
	byKey, byHash = map[uint64]PreparedImage{}, map[uint64]PreparedImage{}
	next := 0
	for _, id := range prompt {
		if c.format.ImageToken == 0 || id != c.format.ImageToken {
			out, keys = append(out, id), append(keys, 0)
			continue
		}
		if next == len(imgs) {
			return nil, nil, nil, nil, fmt.Errorf("llm: the chat has more image tokens than its %d images", len(imgs))
		}
		sum := sha256.Sum256(imgs[next])
		h := binary.LittleEndian.Uint64(sum[:])
		p, ok := byHash[h]
		if !ok {
			if p, ok = c.prepared[h]; !ok {
				var err error
				if p, err = vm.PrepareImage(imgs[next]); err != nil {
					return nil, nil, nil, nil, fmt.Errorf("llm: image %d: %w", next+1, err)
				}
			}
			byHash[h] = p
		}
		// Never 0, which means text.
		key := (h + uint64(next)*0x9e3779b97f4a7c15) | 1
		byKey[key] = p
		next++
		for _, t := range p.Tokens() {
			out, keys = append(out, t), append(keys, key)
		}
	}
	if next != len(imgs) {
		return nil, nil, nil, nil, fmt.Errorf("llm: the chat has %d images, but its prompt has places for %d", len(imgs), next)
	}
	return out, keys, byKey, byHash, nil
}

// hasTools reports whether a request has tools, or tool calls or results.
func hasTools(req *ChatRequest) bool {
	if len(req.Tools) != 0 {
		return true
	}
	for _, m := range req.Messages {
		if m.Role == Tool || len(m.ToolCalls) != 0 {
			return true
		}
	}
	return false
}

func (c *ChatModel) isStop(id int) bool {
	for _, s := range c.format.Stop {
		if id == s {
			return true
		}
	}
	return false
}

// replyParser splits a reply's tokens into its reasoning, its answer, and
// its tool calls.
type replyParser struct {
	format            *Format
	tools             []ToolSpec // the request's
	thinking, content section
	inThought         bool

	// inCall is whether a tool call has started, and call is its text so
	// far.
	inCall bool
	call   []byte
	calls  []ToolCall
}

// add adds a token of the reply, and returns the text that it adds.
func (p *replyParser) add(id int) Delta {
	if t := p.format.Tools; t != nil {
		switch {
		case id == t.Start && !p.inCall:
			p.inCall = true
			p.call = p.call[:0]
			return Delta{}
		case id == t.End && p.inCall:
			p.inCall = false
			tc, err := t.Parse(string(p.call), p.tools)
			if err != nil {
				return p.unparsed(true)
			}
			tc.ID = fmt.Sprintf("call_%d", len(p.calls))
			p.calls = append(p.calls, tc)
			return Delta{}
		case p.inCall:
			p.call = append(p.call, p.format.Tokenizer.Decode([]int{id})...)
			return Delta{}
		}
	}
	switch {
	case id == p.format.ThinkStart:
		p.inThought = true
		p.thinking.skip = p.format.ThinkHeader
		if p.thinking.started {
			p.thinking.sep = "\n\n"
		}
		return Delta{}
	case id == p.format.ThinkEnd && p.inThought:
		p.inThought = false
		p.thinking.pending = p.thinking.pending[:0]
		return Delta{}
	}
	text := p.format.Tokenizer.Decode([]int{id})
	if p.inThought {
		return Delta{Thinking: p.thinking.add(text)}
	}
	return Delta{Content: p.content.add(text)}
}

// startIn starts the reply where the prompt leaves it: in a thought, if the
// prompt starts one that it doesn't end, as Gemma 4's chat template does
// after tools' results.
func (p *replyParser) startIn(prompt []int) {
	f := p.format
	if f.ThinkStart == f.ThinkEnd {
		return
	}
	start, end := lastIndex(prompt, f.ThinkStart), lastIndex(prompt, f.ThinkEnd)
	if start < 0 || start < end {
		return
	}
	p.inThought = true
	// What of the header the prompt has already written.
	written := string(f.Tokenizer.Decode(prompt[start+1:]))
	if rest, ok := strings.CutPrefix(f.ThinkHeader, written); ok {
		p.thinking.skip = rest
	}
}

func lastIndex(s []int, v int) int {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == v {
			return i
		}
	}
	return -1
}

// endCall ends the reply: a tool call that's unfinished is added to the
// content.
func (p *replyParser) endCall() Delta {
	if !p.inCall {
		return Delta{}
	}
	p.inCall = false
	return p.unparsed(false)
}

// unparsed adds a tool call that isn't one to the content, as it was
// written, and returns the text that it adds.
func (p *replyParser) unparsed(ended bool) Delta {
	t := p.format.Tools
	text := append(p.format.Tokenizer.Decode([]int{t.Start}), p.call...)
	if ended {
		text = append(text, p.format.Tokenizer.Decode([]int{t.End})...)
	}
	return Delta{Content: p.content.add(text)}
}

// section is the reasoning or answer of a reply, as it's generated. Its
// space at either end is trimmed, as the chat templates do, and characters
// that are split between tokens are joined.
type section struct {
	text strings.Builder // the section so far
	// pending is text that's held back: space at the end, which may be
	// trimmed, and the start of a character.
	pending []byte
	// skip is text that's dropped if the section continues with it, and
	// sep is then put before what follows.
	skip, sep string
	started   bool // whether text isn't empty
}

func (s *section) add(b []byte) string {
	s.pending = append(s.pending, b...)
	if s.skip != "" {
		if len(s.pending) < len(s.skip) && strings.HasPrefix(s.skip, string(s.pending)) {
			return ""
		}
		s.pending = bytes.TrimPrefix(s.pending, []byte(s.skip))
		s.skip = ""
	}
	if s.sep != "" {
		s.pending = append([]byte(s.sep), s.pending...)
		s.sep = ""
	}
	if !s.started {
		s.pending = bytes.TrimLeftFunc(s.pending, unicode.IsSpace)
	}
	// Up to the end of the last whole character that isn't space.
	n := 0
	for i := 0; i < len(s.pending) && utf8.FullRune(s.pending[i:]); {
		r, size := utf8.DecodeRune(s.pending[i:])
		i += size
		if !unicode.IsSpace(r) {
			n = i
		}
	}
	out := strings.ToValidUTF8(string(s.pending[:n]), "�")
	s.pending = append(s.pending[:0], s.pending[n:]...)
	if out != "" {
		s.started = true
		s.text.WriteString(out)
	}
	return out
}

func (s *section) flush() string {
	out := strings.ToValidUTF8(string(bytes.TrimRightFunc(s.pending, unicode.IsSpace)), "�")
	s.pending = nil
	if out != "" {
		s.text.WriteString(out)
		return out
	}
	return ""
}
