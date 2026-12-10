// Command gemma-chat chats with Gemma 4 (google/gemma-4-12B-it) on the GPU,
// printing its replies as they're generated.
//
//	go run ./cmd/gemma-chat -prompt "Why is the sky blue?"
//
// With -prompt, it answers that and exits; otherwise it reads messages from
// the terminal, a line each, until end of input.  /reset starts a new chat.
//
// -model is the directory with the model's config.json, model.safetensors
// and tokenizer.json: by default $ML_GEMMA4_DIR, or where "hf download
// google/gemma-4-12B-it" puts it.  The 12B model needs about 13 GB of GPU
// memory, and 32 KiB more for each token of the chat.
//
// Gemma 4 can think before it answers, writing its reasoning in a thought
// channel; -think turns that on.  The defaults of -temperature, -top-k and
// -top-p are Google's recommendations.  -temperature 0 always picks the most
// likely token.
//
// As Gemma's chat template does, the reasoning is dropped from the chat once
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
	"github.com/ahmedtd/ml/models/gemma4"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

var (
	model       = flag.String("model", "", "the model's directory (default: $ML_GEMMA4_DIR, or google/gemma-4-12B-it in the Hugging Face cache)")
	prompt      = flag.String("prompt", "", "a message to answer, then exit; if empty, chat in the terminal")
	system      = flag.String("system", "", "a system prompt")
	think       = flag.Bool("think", false, "let the model reason before it answers")
	temperature = flag.Float64("temperature", 1, "sampling temperature; 0 is greedy")
	topK        = flag.Int("top-k", 64, "sample from only the K most likely tokens (0: all)")
	topP        = flag.Float64("top-p", 0.95, "sample from only the most likely tokens with this much probability")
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
		dir, err := gemma4.DefaultDir()
		if err != nil {
			return err
		}
		*model = dir
	}
	if *seed == 0 {
		*seed = rand.Uint64()
	}
	if *maxTokens < 1 || *maxContext < 1 {
		return fmt.Errorf("-max-tokens and -context must be at least 1")
	}

	tok, err := bpe.LoadGemmaTokenizer(filepath.Join(*model, "tokenizer.json"))
	if err != nil {
		return err
	}
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		return err
	}
	defer acc.Close()
	start := time.Now()
	m, err := gemma4.Load(acc, *model, gemma4.Options{MaxContext: *maxContext})
	if err != nil {
		return fmt.Errorf("loading Gemma 4 (the 12B model needs about 13 GB of free GPU memory): %w", err)
	}
	defer m.Close()
	log.Printf("loaded %s in %v; seed %d", *model, time.Since(start).Round(time.Millisecond), *seed)

	c, err := newChat(m, tok)
	if err != nil {
		return err
	}
	c.sampler = llm.Sampler{
		Temperature: *temperature,
		TopK:        *topK,
		TopP:        *topP,
		Rand:        rand.New(rand.NewPCG(*seed, 0)),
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

// chat is a conversation with the model, whose context holds the turns so
// far, each ending in <turn|>\n, as Gemma's chat template writes them.
type chat struct {
	m       *gemma4.Model
	tok     *bpe.GemmaTokenizer
	sampler llm.Sampler
	// stop are the tokens that end a reply: <eos>, <turn|>, and
	// <tool_response|>, as in the model's generation_config.json.
	stop map[int]bool
}

func newChat(m *gemma4.Model, tok *bpe.GemmaTokenizer) (*chat, error) {
	c := &chat{m: m, tok: tok, stop: map[int]bool{}}
	for _, name := range []string{"<eos>", "<turn|>", "<tool_response|>"} {
		id, ok := tok.Token(name)
		if !ok {
			return nil, fmt.Errorf("the tokenizer has no %s", name)
		}
		c.stop[id] = true
	}
	return c, nil
}

func (c *chat) reset() { c.m.Truncate(0) }

var errContext = errors.New("the chat is too long for the context; increase -context, or /reset")

// turnText returns the text that the chat template adds for a user's
// message: the start of the chat if it's the first, the message, and the
// start of the model's turn.  answer is the length of the text up to where
// the model's turn would start in the chat's history; the rest is an empty
// thought, which keeps the model from thinking without -think.
func turnText(first bool, system string, think bool, msg string) (text string, answer int) {
	var b strings.Builder
	if first {
		b.WriteString("<bos>")
		if think || system != "" {
			b.WriteString("<|turn>system\n")
			if think {
				b.WriteString("<|think|>\n")
			}
			b.WriteString(strings.TrimSpace(system) + "<turn|>\n")
		}
	}
	b.WriteString("<|turn>user\n" + strings.TrimSpace(msg) + "<turn|>\n<|turn>model\n")
	answer = b.Len()
	if !think {
		b.WriteString("<|channel>thought\n<channel|>")
	}
	return b.String(), answer
}

// stripThinking removes the thought channels from a reply, and the space
// around it, as the chat template does for the model's earlier turns.
func stripThinking(reply string) string {
	var b strings.Builder
	for _, part := range strings.Split(reply, "<channel|>") {
		before, _, _ := strings.Cut(part, "<|channel>")
		b.WriteString(before)
	}
	return strings.TrimSpace(b.String())
}

// reply adds a message from the user, and writes the model's reply to w as
// it's generated.
func (c *chat) reply(w io.Writer, msg string) error {
	text, answer := turnText(c.m.Len() == 0, *system, *think, msg)
	answerStart := c.m.Len() + len(c.tok.Encode(text[:answer]))
	tokens := c.tok.Encode(text)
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
	var reply []int
	out := utf8Writer{w: w}
	for {
		id := c.sampler.Sample(logits)
		if c.stop[id] {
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

	// Keep only the answer in the chat, as the template does: without the
	// reasoning, or the empty thought.
	start = time.Now()
	c.m.Truncate(answerStart)
	end := c.tok.Encode(stripThinking(string(c.tok.Decode(reply))) + "<turn|>\n")
	if answerStart+len(end) > *maxContext {
		c.m.Truncate(0)
		return errContext
	}
	if _, err = c.m.Append(end); err != nil {
		return err
	}
	if *stats {
		log.Printf("prompt: %d tokens in %v (%.0f/s); reply: %d tokens in %v (%.1f/s); history: %v; chat: %d tokens",
			len(tokens), promptTime.Round(time.Millisecond), float64(len(tokens))/promptTime.Seconds(),
			len(reply), genTime.Round(time.Millisecond), float64(len(reply))/genTime.Seconds(),
			time.Since(start).Round(time.Millisecond), c.m.Len())
	}
	return nil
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
