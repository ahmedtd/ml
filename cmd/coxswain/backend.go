package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/llm/auto"
	"github.com/ahmedtd/ml/models/llm/ollamachat"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/accel"
	olapi "github.com/ollama/ollama/api"
)

// The backends that models run on.
const (
	backendOllama = "ollama" // an Ollama server, through its API
	backendLocal  = "local"  // this repo's models, in this process
)

// ModelRef names a model, and the backend that it runs on.
type ModelRef struct {
	Backend string `json:"backend"`
	// Model is the model's name on the Ollama server, or with backendLocal,
	// a name as auto.Load takes it: "hf:" and a Hugging Face model's, or
	// "ollama:" and one in Ollama's store, or a model's directory.
	Model string `json:"model"`
}

// hasStore reports whether a local model's name says where it's from.
func hasStore(name string) bool {
	return strings.HasPrefix(name, "hf:") || strings.HasPrefix(name, "ollama:")
}

// canonical returns r with the "hf:" prefix that auto.Load lets a Hugging Face
// model's name go without, so that each model has one name.
func (r ModelRef) canonical() ModelRef {
	if r.Backend != backendLocal || r.Model == "" || hasStore(r.Model) {
		return r
	}
	if st, err := os.Stat(r.Model); err == nil && st.IsDir() {
		return r
	}
	r.Model = "hf:" + r.Model
	return r
}

func (r ModelRef) String() string { return r.Backend + " " + r.Model }

// ParseModelRef parses a ModelRef as String writes it.  The backend may be
// left out, if it's defaultBackend, or if the name can only be a local model's.
func ParseModelRef(s, defaultBackend string) (ModelRef, error) {
	f := strings.Fields(s)
	switch {
	case len(f) == 1 && f[0] != backendOllama && f[0] != backendLocal:
		if hasStore(f[0]) {
			defaultBackend = backendLocal
		}
		return ModelRef{defaultBackend, f[0]}.canonical(), nil
	case len(f) == 2 && (f[0] == backendOllama || f[0] == backendLocal):
		return ModelRef{f[0], f[1]}.canonical(), nil
	}
	return ModelRef{}, fmt.Errorf("a model is written [%s|%s] <name>, not %q", backendLocal, backendOllama, s)
}

// modelFlags say which model new conversations use, and how models run.
type modelFlags struct {
	backend    string
	model      string
	think      bool
	maxTokens  int
	maxContext int
	accel      *string
	fp32       bool
	contexts   int
	compactAt  int
	// contextIdle and modelIdle are how long local models' contexts, and the
	// models, are kept without being used, or 0 for always.
	contextIdle, modelIdle time.Duration
}

func (c *modelFlags) SetFlags(f *flag.FlagSet) {
	f.StringVar(&c.backend, "backend", backendLocal, `where new conversations' model runs: "local", on the GPU with this repo's models, or "ollama", through an Ollama server's API`)
	f.StringVar(&c.model, "model", "", `new conversations' model: with -backend local, hf:<name> for one from Hugging Face, or ollama:<name> for one in Ollama's store (default "hf:Qwen/Qwen3-4B"); with -backend ollama, its name on the server (default "gemma4:12b")`)
	f.BoolVar(&c.think, "think", true, "let models reason before they answer, if they can")
	f.IntVar(&c.maxTokens, "max-tokens", 0, "the most tokens in a reply; 0 is as many as fit in the context")
	f.IntVar(&c.maxContext, "context", 0, "the most tokens in a chat, with local models; 0 is as many as the model is made for")
	f.IntVar(&c.contexts, "contexts", 3, "how many chats a local model keeps in memory, so that going on with one doesn't run it all again")
	f.IntVar(&c.compactAt, "compact-at", 48000, "compact a chat, replacing its start with a summary for the model, once it has this many tokens, or 3/4 of what the model can take; 0 is never")
	f.DurationVar(&c.contextIdle, "context-idle", 5*time.Minute, "free a local model's memory of a chat once it hasn't been used for this long; 0 is never")
	f.DurationVar(&c.modelIdle, "model-idle", 15*time.Minute, "free a local model once it hasn't been used for this long; 0 is never")
	c.accel = accel.Flag(f)
	f.BoolVar(&c.fp32, "fp32", false, "with local models, run prompts in fp32 even if the GPU has fast bf16 hardware (slower)")
}

// ref is the model for new conversations.
func (c *modelFlags) ref() (ModelRef, error) {
	r := ModelRef{c.backend, c.model}
	switch {
	case r.Backend != backendOllama && r.Backend != backendLocal:
		return r, fmt.Errorf("unknown -backend %q", r.Backend)
	case r.Model != "":
	case r.Backend == backendOllama:
		r.Model = "gemma4:12b"
	default:
		r.Model = "hf:Qwen/Qwen3-4B"
	}
	return r.canonical(), nil
}

// backend is a model that's ready to chat.
type backend struct {
	chatter llm.Chatter
	opts    ConversationOptions
	// tools are those the model may call: none if it can't.
	tools []Tool
	// vision is whether the model can see images.
	vision bool
	// maxContext is the most tokens in a chat, or 0 if that isn't known.
	maxContext int
}

// modelSource gives Conversations their models.
type modelSource interface {
	// acquire returns a model that's ready to chat, loading it if need be,
	// for use until release is called.  It waits for others to release the
	// models that are in the way, or for ctx.
	acquire(ctx context.Context, ref ModelRef) (b *backend, release func(), err error)
	// check returns an error if there's no such model, without loading it.
	check(ctx context.Context, ref ModelRef) error
	// vision reports whether a model can see images, if that's known.
	vision(ref ModelRef) (can, known bool)
	// toolsFor returns the tools that a model is given, and whether that's
	// known.  If it isn't, they're those that it's given if it can call tools.
	toolsFor(ref ModelRef) (tools []Tool, known bool)
	// context returns the most tokens in a chat with a model, or 0 if that
	// isn't known, and how many a chat is compacted at, or 0 for never.
	context(ref ModelRef) (most, compactAt int)
	// available lists models that there are.
	available(ctx context.Context) []ModelRef
}

// models is the modelSource for real models.
//
// It keeps at most one local model loaded, the last one used, since they
// take much of the GPU's memory, and frees it and its contexts when they haven't
// been used for a while.  They're loaded, or run, again when they're needed.
type models struct {
	flags *modelFlags
	tools []Tool

	// turn holds a value while a local model is in use, or being loaded.
	// It guards the fields after it.
	turn     chan struct{}
	acc      toolbox.Accelerator
	closeAcc func()
	local    *auto.Model // nil if none is loaded
	localRef ModelRef
	used     time.Time // when local was last used

	// closing ends freeIdle's loop, which closes closed.
	closing, closed chan struct{}

	mu sync.Mutex
	// infos are what's known of the models that have been used.
	infos map[ModelRef]modelInfo
}

type modelInfo struct {
	vision     bool
	tools      []Tool
	maxContext int
}

func newModels(flags *modelFlags) *models {
	m := &models{
		flags: flags,
		tools: []Tool{ReadFileTool{}, EditFileTool{}, BashTool{}, &HTTPTool{}},
		turn:  make(chan struct{}, 1),
		infos: map[ModelRef]modelInfo{},

		closing: make(chan struct{}),
		closed:  make(chan struct{}),
	}
	go func() {
		defer close(m.closed)
		tick := time.NewTicker(idleInterval)
		defer tick.Stop()
		for {
			select {
			case now := <-tick.C:
				m.freeIdle(now)
			case <-m.closing:
				return
			}
		}
	}()
	return m
}

// idleInterval is how often there's a check for what hasn't been used.
const idleInterval = 15 * time.Second

// freeIdle frees the local model, or its contexts, if they haven't been used
// for long enough as of now.
func (m *models) freeIdle(now time.Time) {
	select {
	case m.turn <- struct{}{}:
	default:
		return // it's in use
	}
	defer func() { <-m.turn }()
	if m.local == nil {
		return
	}
	if d := m.flags.modelIdle; d > 0 && now.Sub(m.used) >= d {
		m.unload()
		log.Printf("freed %s, which wasn't being used", m.localRef.Model)
		return
	}
	if d := m.flags.contextIdle; d > 0 {
		if n := m.local.FreeIdle(now.Add(-d)); n > 0 {
			log.Printf("freed %d of %s's chats, which weren't being used", n, m.localRef.Model)
		}
	}
}

// close frees the local model.  No model may be in use.
func (m *models) close() {
	close(m.closing)
	<-m.closed
	m.turn <- struct{}{}
	defer func() { <-m.turn }()
	m.unload()
	if m.acc != nil {
		m.closeAcc()
		m.acc = nil
	}
}

func (m *models) unload() {
	if m.local != nil {
		m.local.Close()
		m.local = nil
	}
}

func (m *models) acquire(ctx context.Context, ref ModelRef) (*backend, func(), error) {
	b := &backend{
		opts:  ConversationOptions{Think: m.flags.think, MaxTokens: m.flags.maxTokens},
		tools: m.tools,
	}
	release := func() {}
	switch ref.Backend {
	case backendOllama:
		oc, info, err := m.ollama(ctx, ref)
		if err != nil {
			return nil, nil, err
		}
		b.opts.Sampler = info.Sampler
		if !info.Thinking {
			b.opts.Think = false
		}
		if !info.Tools {
			b.tools = nil
		}
		b.vision, b.maxContext = info.Vision, info.MaxContext
		b.chatter = oc

	case backendLocal:
		select {
		case m.turn <- struct{}{}:
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		}
		if err := m.load(ref); err != nil {
			<-m.turn
			return nil, nil, err
		}
		// A chat that gets longer needs more.
		if acc, ok := m.acc.(interface{ AvailableMemory() (uint64, bool) }); ok {
			if n, ok := acc.AvailableMemory(); ok && n < lowMemory {
				m.local.Trim(1)
			}
		}
		b.opts.Sampler = m.local.Sampler(b.opts.Think)
		b.opts.Sampler.Rand = rand.New(rand.NewPCG(rand.Uint64(), 0))
		if !m.local.CanCallTools() {
			b.tools = nil
		}
		b.vision, b.maxContext = m.local.CanSeeImages(), m.local.MaxContext()
		b.chatter = m.local
		release = func() {
			m.used = time.Now()
			<-m.turn
		}

	default:
		return nil, nil, fmt.Errorf("unknown backend %q", ref.Backend)
	}
	m.mu.Lock()
	m.infos[ref] = modelInfo{b.vision, b.tools, b.maxContext}
	m.mu.Unlock()
	return b, release, nil
}

// lowMemory is how little of the GPU's memory can be left, in bytes, for a local
// model to keep more chats than the last.
const lowMemory = 8 << 30

// load makes ref the loaded local model.
func (m *models) load(ref ModelRef) error {
	if m.local != nil && m.localRef == ref {
		return nil
	}
	// Before giving up the one that's loaded.
	if err := auto.Check(ref.Model); err != nil {
		return err
	}
	if m.acc == nil {
		acc, closeAcc, desc, err := accel.Open(*m.flags.accel, log.Printf)
		if err != nil {
			return err
		}
		log.Printf("running local models on %s", desc)
		m.acc, m.closeAcc = acc, closeAcc
	}
	m.unload()
	start := time.Now()
	maxContext := m.flags.maxContext
	if maxContext <= 0 {
		maxContext = auto.LongestContext
	}
	local, err := auto.Load(m.acc, ref.Model, auto.Options{MaxContext: maxContext, FP32: m.flags.fp32})
	if err != nil {
		return fmt.Errorf("while loading %s: %w", ref.Model, err)
	}
	log.Printf("loaded %s in %v, for chats of up to %d tokens", ref.Model, time.Since(start).Round(time.Millisecond), local.MaxContext())
	local.SetMaxContexts(m.flags.contexts)
	m.local, m.localRef = local, ref
	return nil
}

func (m *models) ollama(ctx context.Context, ref ModelRef) (*ollamachat.Chatter, *ollamachat.Info, error) {
	client, err := olapi.ClientFromEnvironment()
	if err != nil {
		return nil, nil, fmt.Errorf("while creating Ollama client: %w", err)
	}
	oc := ollamachat.New(client, ref.Model)
	info, err := oc.Info(ctx)
	if err != nil {
		return nil, nil, fmt.Errorf("while getting the model's details: %w", err)
	}
	return oc, info, nil
}

func (m *models) check(ctx context.Context, ref ModelRef) error {
	switch ref.Backend {
	case backendOllama:
		_, _, err := m.ollama(ctx, ref)
		return err
	case backendLocal:
		return auto.Check(ref.Model)
	}
	return fmt.Errorf("unknown backend %q", ref.Backend)
}

func (m *models) vision(ref ModelRef) (can, known bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	info, known := m.infos[ref]
	return info.vision, known
}

func (m *models) toolsFor(ref ModelRef) (tools []Tool, known bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if info, ok := m.infos[ref]; ok {
		return info.tools, true
	}
	return m.tools, false
}

func (m *models) context(ref ModelRef) (most, compactAt int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	most = m.infos[ref].maxContext
	return most, compactLimit(m.flags.compactAt, most)
}

func (m *models) available(ctx context.Context) []ModelRef {
	var refs []ModelRef
	for _, name := range auto.Available() {
		refs = append(refs, ModelRef{backendLocal, name})
	}
	// There may be no server.
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	if client, err := olapi.ClientFromEnvironment(); err == nil {
		if list, err := client.List(ctx); err == nil {
			for _, om := range list.Models {
				refs = append(refs, ModelRef{backendOllama, om.Name})
			}
		}
	}
	return refs
}
