package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/llm/auto"
	"github.com/ahmedtd/ml/models/llm/ollamachat"
	"github.com/ahmedtd/ml/toolbox/accel"
	olapi "github.com/ollama/ollama/api"
)

// backendFlags choose the model to chat with, for every user interface.
type backendFlags struct {
	backend    string
	model      string
	think      bool
	maxTokens  int
	maxContext int
	accel      *string
	fp32       bool
}

func (c *backendFlags) SetFlags(f *flag.FlagSet) {
	f.StringVar(&c.backend, "backend", "ollama", `where the model runs: "ollama", through an Ollama server's API, or "local", on the GPU with this repo's models`)
	f.StringVar(&c.model, "model", "", `the model: its name in Ollama (default "gemma4:12b") with -backend ollama, or as cmd/chat's -model takes it (default "Qwen/Qwen3-4B") with -backend local`)
	f.BoolVar(&c.think, "think", true, "let the model reason before it answers, if it can")
	f.IntVar(&c.maxTokens, "max-tokens", 0, "the most tokens in a reply; 0 is as many as fit in the context")
	f.IntVar(&c.maxContext, "context", 8192, "the most tokens in the chat, with -backend local")
	c.accel = accel.Flag(f)
	f.BoolVar(&c.fp32, "fp32", false, "with -backend local, run prompts in fp32 even if the GPU has fast bf16 hardware (slower)")
}

// backend is a model that's ready to chat.
type backend struct {
	chatter llm.Chatter
	model   string
	opts    ConversationOptions
	// tools are those the model may call: none if it can't.
	tools []Tool
	// vision is whether the model can see images.
	vision bool
	// close releases the model, which mustn't be in use.
	close func()
}

// open loads the model, or connects to it.
func (c *backendFlags) open(ctx context.Context) (*backend, error) {
	b := &backend{
		model: c.model,
		opts: ConversationOptions{
			Think:     c.think,
			MaxTokens: c.maxTokens,
		},
		tools: []Tool{&HTTPTool{}},
		close: func() {},
	}
	switch c.backend {
	case "ollama":
		if b.model == "" {
			b.model = "gemma4:12b"
		}
		olClient, err := olapi.ClientFromEnvironment()
		if err != nil {
			return nil, fmt.Errorf("while creating Ollama client: %w", err)
		}
		oc := ollamachat.New(olClient, b.model)
		info, err := oc.Info(ctx)
		if err != nil {
			return nil, fmt.Errorf("while getting the model's details: %w", err)
		}
		b.opts.Sampler = info.Sampler
		if !info.Thinking {
			b.opts.Think = false
		}
		if !info.Tools {
			b.tools = nil
		}
		b.vision = info.Vision
		b.chatter = oc

	case "local":
		if b.model == "" {
			b.model = "Qwen/Qwen3-4B"
		}
		acc, closeAcc, desc, err := accel.Open(*c.accel, log.Printf)
		if err != nil {
			return nil, err
		}
		log.Printf("running on %s", desc)
		m, err := auto.Load(acc, b.model, auto.Options{MaxContext: c.maxContext, FP32: c.fp32})
		if err != nil {
			closeAcc()
			return nil, fmt.Errorf("while loading %s: %w", b.model, err)
		}
		b.close = func() {
			m.Close()
			closeAcc()
		}
		b.opts.Sampler = m.Sampler(c.think)
		b.opts.Sampler.Rand = rand.New(rand.NewPCG(rand.Uint64(), 0))
		b.chatter = m
		if !m.CanCallTools() {
			b.tools = nil
		}
		b.vision = m.CanSeeImages()

	default:
		return nil, fmt.Errorf("unknown -backend %q", c.backend)
	}
	return b, nil
}
