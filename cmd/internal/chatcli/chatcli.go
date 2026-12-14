// Package chatcli chats with an llm.Chatter in the terminal.
package chatcli

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/ahmedtd/ml/models/llm"
)

// Options are how to chat.
type Options struct {
	// System is the system prompt, if any.
	System string
	// Think, Sampler and MaxTokens are as in llm.ChatRequest.
	Think     bool
	Sampler   llm.Sampler
	MaxTokens int
	// Stats logs the speed after each reply.
	Stats bool
	// Images are sent with the first message, of each chat.
	Images []llm.Image
}

// Run answers prompt and returns, if it isn't empty. Otherwise it reads
// messages from stdin, a line each, until the end of input; /reset starts a
// new chat. The replies are written to stdout as they're generated.
func Run(ctx context.Context, c llm.Chatter, prompt string, opts Options) error {
	s := &session{c: c, opts: opts, out: os.Stdout}
	if fi, err := os.Stdout.Stat(); err == nil && fi.Mode()&os.ModeCharDevice != 0 {
		s.dim, s.undim = "\x1b[2m", "\x1b[0m"
	}
	s.reset()
	if prompt != "" {
		return s.reply(ctx, prompt)
	}

	in := bufio.NewScanner(os.Stdin)
	in.Buffer(nil, 1<<20)
	for {
		fmt.Fprint(os.Stderr, "> ")
		if !in.Scan() {
			fmt.Fprintln(os.Stderr)
			return in.Err()
		}
		msg := strings.TrimSpace(in.Text())
		switch msg {
		case "":
			continue
		case "/reset":
			s.reset()
			continue
		}
		err := s.reply(ctx, msg)
		if errors.Is(err, llm.ErrContextFull) {
			log.Printf("%v; /reset to start a new chat", err)
			continue
		}
		if err != nil {
			return err
		}
	}
}

type session struct {
	c          llm.Chatter
	opts       Options
	out        io.Writer
	dim, undim string // around the reasoning, in a terminal
	msgs       []llm.Message
}

func (s *session) reset() {
	s.msgs = nil
	if s.opts.System != "" {
		s.msgs = append(s.msgs, llm.Message{Role: llm.System, Content: s.opts.System})
	}
}

// reply adds a message from the user to the chat, and writes the reply as
// it's generated.
func (s *session) reply(ctx context.Context, msg string) error {
	user := llm.Message{Role: llm.User, Content: msg}
	if !slices.ContainsFunc(s.msgs, func(m llm.Message) bool { return m.Role == llm.User }) {
		user.Images = s.opts.Images
	}
	msgs := append(s.msgs, user)
	updates := make(chan llm.Delta)
	done := make(chan error, 1)
	go func() {
		var thinking bool
		var err error
		write := func(text string) {
			if err == nil {
				_, err = io.WriteString(s.out, text)
			}
		}
		for d := range updates {
			if d.Thinking != "" && !thinking {
				thinking = true
				write(s.dim)
			}
			if d.Content != "" && thinking {
				thinking = false
				write(s.undim + "\n\n")
			}
			write(d.Thinking + d.Content)
		}
		if thinking {
			write(s.undim)
		}
		done <- err
	}()
	resp, err := s.c.Chat(ctx, &llm.ChatRequest{
		Messages:  msgs,
		Think:     s.opts.Think,
		Sampler:   s.opts.Sampler,
		MaxTokens: s.opts.MaxTokens,
	}, updates)
	if werr := <-done; err == nil {
		err = werr
	}
	if err != nil {
		return err
	}
	switch resp.DoneReason {
	case llm.DoneLength:
		fmt.Fprint(s.out, " [reply cut off at -max-tokens]")
	case llm.DoneContext:
		fmt.Fprint(s.out, " [reply cut off: the context is full]")
	}
	fmt.Fprintln(s.out)
	s.msgs = append(msgs, resp.Message)

	if s.opts.Stats {
		log.Printf("prompt: %d tokens, %d new in %v (%.0f/s); reply: %d tokens in %v (%.1f/s)",
			resp.PromptTokens, resp.PromptEvaluated, resp.PromptDuration.Round(time.Millisecond),
			float64(resp.PromptEvaluated)/resp.PromptDuration.Seconds(),
			resp.ReplyTokens, resp.ReplyDuration.Round(time.Millisecond),
			float64(resp.ReplyTokens)/resp.ReplyDuration.Seconds())
	}
	return nil
}
