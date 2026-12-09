// Command qwen-chat chats with Qwen3-4B on the GPU, printing its replies as
// they're generated.
//
//	go run ./cmd/qwen-chat -prompt "Why is the sky blue?"
//
// With -prompt, it answers that and exits; otherwise it reads messages from
// the terminal, a line each, until end of input. /reset starts a new chat.
//
// -model is the checkpoint, with HF's tensor names: by default
// qwen_3_4b.safetensors in $ML_TEXT_ENCODERS_DIR, or in ComfyUI's
// models/text_encoders. That's the checkpoint Z-Image uses, which is all of
// Qwen3-4B. It needs about 9 GB of GPU memory, and 288 KiB more for each
// token of the chat.
//
// Qwen3 can think before it answers, writing its reasoning between <think>
// and </think>; -think turns that on. The defaults of -temperature, -top-k and
// -top-p are Qwen's recommendations for each mode. -temperature 0 always
// picks the most likely token.
//
// As Qwen's chat template does, the reasoning is dropped from the chat once
// the reply is complete, so later turns see only the answers.
package main

import (
	"bufio"
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/qwen3"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

var (
	model       = flag.String("model", "", "Qwen3-4B .safetensors (default: qwen_3_4b.safetensors in $ML_TEXT_ENCODERS_DIR or ~/project/ComfyUI/models/text_encoders)")
	prompt      = flag.String("prompt", "", "a message to answer, then exit; if empty, chat in the terminal")
	system      = flag.String("system", "", "a system prompt")
	think       = flag.Bool("think", false, "let the model reason before it answers")
	temperature = flag.Float64("temperature", -1, "sampling temperature; 0 is greedy (default 0.6 with -think, 0.7 without)")
	topK        = flag.Int("top-k", 20, "sample from only the K most likely tokens (0: all)")
	topP        = flag.Float64("top-p", -1, "sample from only the most likely tokens with this much probability (default 0.95 with -think, 0.8 without)")
	seed        = flag.Uint64("seed", 0, "sampling seed (0: random)")
	maxTokens   = flag.Int("max-tokens", 4096, "the most tokens in a reply")
	maxContext  = flag.Int("context", 8192, "the most tokens in the chat")
	stats       = flag.Bool("stats", true, "print the speed after each reply")
)

func main() {
	flag.Parse()
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	if *model == "" {
		dir := os.Getenv("ML_TEXT_ENCODERS_DIR")
		if dir == "" {
			home, err := os.UserHomeDir()
			if err != nil {
				return err
			}
			dir = filepath.Join(home, "project/ComfyUI/models/text_encoders")
		}
		*model = filepath.Join(dir, "qwen_3_4b.safetensors")
	}
	if *temperature < 0 {
		*temperature = map[bool]float64{true: 0.6, false: 0.7}[*think]
	}
	if *topP < 0 {
		*topP = map[bool]float64{true: 0.95, false: 0.8}[*think]
	}
	if *seed == 0 {
		*seed = rand.Uint64()
	}
	if *maxTokens < 1 || *maxContext < 1 {
		return fmt.Errorf("-max-tokens and -context must be at least 1")
	}

	tok, err := bpe.NewQwenTokenizer()
	if err != nil {
		return err
	}
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		return err
	}
	defer acc.Close()
	cfg := qwen3.Qwen3_4B
	cfg.MaxContext = *maxContext
	start := time.Now()
	m, err := qwen3.Load(acc, *model, cfg)
	if err != nil {
		return fmt.Errorf("loading Qwen3-4B (it needs about 9 GB of free GPU memory): %w", err)
	}
	defer m.Close()
	log.Printf("loaded %s in %v; seed %d", *model, time.Since(start).Round(time.Millisecond), *seed)

	c := &chat{
		m:   m,
		tok: tok,
		sampler: llm.Sampler{
			Temperature: *temperature,
			TopK:        *topK,
			TopP:        *topP,
			Rand:        rand.New(rand.NewPCG(*seed, 0)),
		},
	}
	if *prompt != "" {
		return c.reply(os.Stdout, *prompt)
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
			c.reset()
			continue
		}
		if err := c.reply(os.Stdout, msg); err != nil {
			return err
		}
	}
}

// chat is a conversation with the model, whose context holds the messages
// so far, each ending in <|im_end|>\n.
type chat struct {
	m       *qwen3.Model
	tok     *bpe.QwenTokenizer
	sampler llm.Sampler
}

func (c *chat) reset() { c.m.Truncate(0) }

var errContext = errors.New("the chat is too long for the context; increase -context, or /reset")

// reply adds a message from the user, and writes the model's reply to w as
// it's generated.
func (c *chat) reply(w io.Writer, msg string) error {
	var text strings.Builder
	if c.m.Len() == 0 && *system != "" {
		text.WriteString("<|im_start|>system\n" + *system + "<|im_end|>\n")
	}
	text.WriteString("<|im_start|>user\n" + msg + "<|im_end|>\n<|im_start|>assistant\n")
	answerStart := c.m.Len() + len(c.tok.Encode(text.String()))
	if !*think {
		// Qwen's template turns thinking off with an empty thought.
		text.WriteString("<think>\n\n</think>\n\n")
	}
	tokens := c.tok.Encode(text.String())
	if c.m.Len()+len(tokens) > *maxContext {
		return errContext
	}

	start := time.Now()
	logits, err := c.m.Append(tokens)
	if err != nil {
		return err
	}
	promptTime := time.Since(start)
	start = time.Now()
	imEnd, _ := bpe.QwenToken("<|im_end|>")
	var reply []int
	out := utf8Writer{w: w}
	for {
		id := c.sampler.Sample(logits)
		if id == imEnd || id == bpe.QwenEndOfText {
			break
		}
		reply = append(reply, id)
		if err := out.write(c.tok.Decode([]int{id})); err != nil {
			return err
		}
		if len(reply) == *maxTokens {
			fmt.Fprint(w, " [reply cut off at -max-tokens]")
			break
		}
		if c.m.Len() == *maxContext {
			fmt.Fprintln(w)
			return errContext
		}
		if logits, err = c.m.Append([]int{id}); err != nil {
			return err
		}
	}
	if err := out.flush(); err != nil {
		return err
	}
	fmt.Fprintln(w)
	genTime := time.Since(start)
	if *stats {
		log.Printf("prompt: %d tokens in %v (%.0f/s); reply: %d tokens in %v (%.1f/s); chat: %d tokens",
			len(tokens), promptTime.Round(time.Millisecond), float64(len(tokens))/promptTime.Seconds(),
			len(reply), genTime.Round(time.Millisecond), float64(len(reply))/genTime.Seconds(), c.m.Len())
	}

	// Keep only the answer in the chat, as the template does: without the
	// reasoning, or the empty thought.
	answer := string(c.tok.Decode(reply))
	if _, after, ok := strings.Cut(answer, "</think>"); ok {
		answer = after
	}
	answer = strings.TrimLeft(answer, "\n")
	c.m.Truncate(answerStart)
	end := c.tok.Encode(answer + "<|im_end|>\n")
	if answerStart+len(end) > *maxContext {
		c.m.Truncate(0)
		return errContext
	}
	_, err = c.m.Append(end)
	return err
}

// utf8Writer writes bytes as soon as they're whole UTF-8 characters, since a
// token can end partway through one.
type utf8Writer struct {
	w       io.Writer
	pending []byte
}

func (u *utf8Writer) write(b []byte) error {
	u.pending = append(u.pending, b...)
	n := 0
	for n < len(u.pending) && utf8.FullRune(u.pending[n:]) {
		_, size := utf8.DecodeRune(u.pending[n:])
		n += size
	}
	if _, err := u.w.Write(u.pending[:n]); err != nil {
		return err
	}
	u.pending = bytes.Clone(u.pending[n:])
	return nil
}

func (u *utf8Writer) flush() error {
	_, err := u.w.Write(u.pending)
	u.pending = nil
	return err
}
