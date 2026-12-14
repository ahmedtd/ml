package llm

import (
	"bytes"
	"context"
	"fmt"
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

// Tokenizer converts between text and a model's tokens.
type Tokenizer interface {
	Encode(text string) []int
	Decode(tokens []int) []byte
}

// Format is how a model's chats are written: its chat template and the
// tokens that are special in replies.
type Format struct {
	Tokenizer Tokenizer
	// Render writes a chat as the model's chat template does, followed by
	// the start of the assistant's reply.
	Render func(msgs []Message, think bool) (string, error)
	// Stop are the tokens that end a reply.
	Stop []int
	// ThinkStart and ThinkEnd are the tokens around the model's reasoning
	// in a reply, and ThinkHeader is the text that follows ThinkStart
	// before the reasoning itself, if any.
	ThinkStart, ThinkEnd int
	ThinkHeader          string
}

// ChatModel is a Chatter that runs a Model.
//
// Between requests, it keeps the tokens of the last chat and its reply in
// the model's context, so that the next request runs only the tokens after
// those that it has in common with them. A chat that adds to the last one
// runs only what was added, and the end of the last reply (whose reasoning
// is dropped from the chat).
//
// It handles one request at a time. The model mustn't be used otherwise
// while the ChatModel is.
type ChatModel struct {
	model  Model
	format Format

	mu sync.Mutex
	// context are the tokens in the model's context.
	context []int
}

var _ Chatter = (*ChatModel)(nil)

// NewChatModel returns a ChatModel for a model whose chats are written in
// format. It starts with a new context.
func NewChatModel(m Model, format Format) *ChatModel {
	m.Truncate(0)
	return &ChatModel{model: m, format: format}
}

// Reset empties the model's context.
func (c *ChatModel) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.reset()
}

func (c *ChatModel) reset() {
	c.model.Truncate(0)
	c.context = nil
}

// Chat implements Chatter. If ctx is cancelled during the reply, it returns
// the reply so far, as well as ctx's error.
func (c *ChatModel) Chat(ctx context.Context, req *ChatRequest, updates chan<- Delta) (*ChatResponse, error) {
	if updates != nil {
		defer close(updates)
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	text, err := c.format.Render(req.Messages, req.Think)
	if err != nil {
		return nil, err
	}
	prompt := c.format.Tokenizer.Encode(text)
	if len(prompt) == 0 {
		return nil, fmt.Errorf("llm: empty prompt")
	}
	maxContext := c.model.MaxContext()
	if len(prompt) > maxContext {
		return nil, fmt.Errorf("%w (%d tokens, with room for %d)", ErrContextFull, len(prompt), maxContext)
	}

	// Keep what the context has in common with the prompt, but at least
	// the prompt's last token has to be run, for its logits.
	n := 0
	for n < min(len(c.context), len(prompt)-1) && c.context[n] == prompt[n] {
		n++
	}
	resp := &ChatResponse{
		Message:         Message{Role: Assistant},
		PromptTokens:    len(prompt),
		PromptEvaluated: len(prompt) - n,
	}
	start := time.Now()
	c.model.Truncate(n)
	c.context = c.context[:n]
	logits, err := c.model.Append(prompt[n:])
	if err != nil {
		c.reset()
		return nil, err
	}
	c.context = append(c.context, prompt[n:]...)
	resp.PromptDuration = time.Since(start)

	start = time.Now()
	sampler := req.Sampler
	p := replyParser{format: &c.format}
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
		resp.ReplyDuration = time.Since(start)
		return resp, err
	}
	for {
		if err := ctx.Err(); err != nil {
			return finish("", err)
		}
		id := sampler.SampleAfter(logits, c.context)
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
		if len(c.context) == maxContext {
			return finish(DoneContext, nil)
		}
		if logits, err = c.model.Append([]int{id}); err != nil {
			c.reset()
			return finish("", err)
		}
		c.context = append(c.context, id)
	}
}

func (c *ChatModel) isStop(id int) bool {
	for _, s := range c.format.Stop {
		if id == s {
			return true
		}
	}
	return false
}

// replyParser splits a reply's tokens into its reasoning and its answer.
type replyParser struct {
	format            *Format
	thinking, content section
	inThought         bool
}

// add adds a token of the reply, and returns the text that it adds.
func (p *replyParser) add(id int) Delta {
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
