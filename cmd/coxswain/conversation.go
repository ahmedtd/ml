package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ahmedtd/ml/models/llm"
)

// ConversationOptions are the settings of each request a Conversation makes.
type ConversationOptions struct {
	Think     bool
	Sampler   llm.Sampler
	MaxTokens int
}

// defaultSystemPrompt is the start of the system prompt of new conversations,
// until the user edits it: see newSystemPrompt.
const defaultSystemPrompt = `You are Coxswain, an agent that works on the user's computer, using tools.

Be careful.  This is the user's real machine, and mistakes may not be undoable.  Look before you change anything, and make the smallest change that does the job.  Never delete, overwrite or publish something unless the user asked for that.  If a request is ambiguous and a wrong guess would do harm, ask first.

Be resourceful.  When a question needs counting, calculating or searching, write a small program or command to do it, rather than working it out in your head.

Don't assume: check.  Read the code before describing it.  Run the tests before and after a change.  Measure before saying that something is faster.  If you couldn't check something, say so.

Stay in bounds.  Your current directory is a scratch directory, made for this conversation: put helper programs, test data and notes there.  The user's own files, such as their projects, are elsewhere, so use absolute paths for them, and start commands that work on a project with cd and its path.  Change them only as the user's request needs.  If the user hasn't said where their project is, ask, rather than searching for it.

If a call is denied, don't try to get the same effect another way.  Say what you need and why, and ask.

When writing code for the user's project, follow the existing conventions of the project.  Follow standard software engineering best practices: keep code structured for future extensibility (within reason), write and run tests (idiomatic for the language or framework of the project you are working on) to verify your changes.

When you're done, say briefly what you did, what you checked, and what's left.`

func newSystemPrompt(env ToolEnv) string {
	return defaultSystemPrompt + fmt.Sprintf("\n\nThe current directory is %s.", env.Dir)
}

// Conversation is a chat between the user and a model, which may call tools.
//
// It starts with a system prompt, which the user can edit until they send the
// first message.
type Conversation struct {
	id      string
	created time.Time
	models  modelSource
	// parent is the ID of the conversation that this is a sub-conversation
	// of, or "", and purpose what it's for: see subSpec.  configure is too.
	parent, purpose string
	configure       func(b *backend)
	// review, if set, gives a model's opinion of an action.
	review func(ctx context.Context, c *Conversation, a Approval) (Verdict, string, error)
	// initialModel and initialSystem are what a new one started with.
	initialModel  ModelRef
	initialSystem string
	// store is where it's saved, or nil if it isn't.
	store *store
	// onSummary, if set, is called when its summary changes, with lock held.
	onSummary func()

	// Lock guards access to all fields below.
	lock sync.Mutex

	model   ModelRef
	system  string
	updated time.Time

	// title is from the model, or "" if it hasn't given one, in titleTries
	// tries.  cancelTitle stops it, if it's being asked.
	title       string
	titleTries  int
	cancelTitle context.CancelFunc

	messageHistory      []llm.Message
	unsubmittedMessages []llm.Message

	// approvals are those of the calls that messages are the results of, by
	// the messages' indices in messageHistory.  pending is the action that's
	// waiting for approval, if there is one, and decided gets the user's
	// decision.  What they point to doesn't change.
	approvals map[int]*Approval
	pending   *Approval
	decided   chan<- Decision

	// saved is how many messages of messageHistory are in the store, and
	// saveErr the error of the last save.
	saved   int
	saveErr error

	// compactions are those so far, of which the last is in use.  compacting
	// is whether one is being made, compactAsk the user's request for one that
	// hasn't been, compactErr why the last couldn't be, and compactRetry how
	// many tokens there have to be to try again.  See compact.go.
	compactions  []Compaction
	compacting   bool
	compactAsk   *compactAsk
	compactErr   error
	compactRetry int

	// usage is how much of the context is used, as of the last reply, and
	// lastReply about that.
	usage     contextUsage
	lastReply *ReplyStats

	// partial is the reply that is being generated, if one is, and loading
	// whether it's waiting for its model.
	partial *llm.Message
	loading bool

	// pumping is whether Pump is running, and cancel cancels it.
	pumping bool
	cancel  context.CancelFunc

	// err is what the last Pump to finish returned.
	err error

	changeChan chan struct{}
}

// newConversation returns a conversation that was saved as c, with its
// messages, or a new one.
func newConversation(models modelSource, c storedConversation, msgs []llm.Message) *Conversation {
	title := ""
	if c.Titled {
		title = c.Title
	}
	return &Conversation{
		id:             c.ID,
		parent:         c.Parent,
		purpose:        c.Purpose,
		title:          title,
		approvals:      map[int]*Approval{},
		created:        c.Created,
		models:         models,
		model:          c.Model,
		system:         c.System,
		updated:        c.Updated,
		messageHistory: msgs,
		saved:          len(msgs),
		compactions:    c.Compactions,
		usage:          c.Usage,
		changeChan:     make(chan struct{}),
	}
}

// ScratchDir is the conversation's current directory, which its tools work in,
// and which is for its temporary files.  It exists once the user has sent a
// message.  It has nothing to do with this process's current directory, since
// conversations can be about different projects.  A sub-conversation's is its
// parent's.
func (c *Conversation) ScratchDir() string {
	return filepath.Join("/tmp", "coxswain-"+cmp.Or(c.parent, c.id))
}

// env is what its tools work with.
func (c *Conversation) env(vision bool) ToolEnv {
	return ToolEnv{Dir: c.ScratchDir(), Vision: vision}
}

// makeScratchDir makes ScratchDir, if it isn't there: the system may have
// deleted it since the conversation was last used.
func (c *Conversation) makeScratchDir() error {
	if err := os.Mkdir(c.ScratchDir(), 0o700); err != nil && !errors.Is(err, fs.ErrExist) {
		return fmt.Errorf("while making the scratch directory: %w", err)
	}
	return nil
}

// titleLocked is the title, or until the model gives one, the start of the
// first message from the user.
func (c *Conversation) titleLocked() string {
	if c.title != "" {
		return c.title
	}
	for _, msgs := range [][]llm.Message{c.messageHistory, c.unsubmittedMessages} {
		for _, m := range msgs {
			if m.Role == llm.User {
				return shorten(strings.Join(strings.Fields(m.Content), " "))
			}
		}
	}
	return ""
}

// startTitle reports whether to ask the model for a title now, and which try
// that is, from 1.  If so, finishTitle has to be called.  ctx ends if the user
// adds a message, whose reply the model is needed for.
func (c *Conversation) startTitle(parent context.Context) (ctx context.Context, try int, ok bool) {
	c.lock.Lock()
	defer c.lock.Unlock()
	replied := slices.ContainsFunc(c.messageHistory, func(m llm.Message) bool { return m.Role == llm.Assistant && m.Content != "" })
	if c.title != "" || c.titleTries == maxTitleTries || c.cancelTitle != nil || c.pumping || len(c.unsubmittedMessages) > 0 || !replied {
		return nil, 0, false
	}
	c.titleTries++
	ctx, c.cancelTitle = context.WithCancel(parent)
	return ctx, c.titleTries, true
}

// finishTitle sets the title, if it isn't "".  If the try was cancelled, it
// doesn't count.
func (c *Conversation) finishTitle(title string, cancelled bool) {
	c.lock.Lock()
	defer c.lock.Unlock()
	c.cancelTitle()
	c.cancelTitle = nil
	if cancelled {
		c.titleTries--
	}
	if title != "" {
		c.title = title
		c.saveLocked()
		c.notifySummaryLocked()
	}
}

func (c *Conversation) startedLocked() bool {
	return len(c.messageHistory)+len(c.unsubmittedMessages) > 0
}

func (c *Conversation) summary() Summary {
	c.lock.Lock()
	defer c.lock.Unlock()
	return Summary{
		ID:      c.id,
		Title:   c.titleLocked(),
		Model:   c.model,
		Updated: c.updated,
		Pumping: c.pumping,
		Parent:  c.parent,
		Purpose: c.purpose,

		NeedsApproval: c.pending != nil,
	}
}

// untouched reports whether it's as Sessions.New made it.
func (c *Conversation) untouched() bool {
	c.lock.Lock()
	defer c.lock.Unlock()
	return !c.startedLocked() && c.initialSystem != "" && c.system == c.initialSystem && c.model == c.initialModel
}

// saveLocked saves what has changed, if the conversation has messages.
func (c *Conversation) saveLocked() {
	if c.store == nil || len(c.messageHistory) == 0 {
		return
	}
	c.saveErr = c.store.save(c.storedLocked(), c.saved, c.messageHistory[c.saved:], c.approvals)
	if c.saveErr == nil {
		c.saved = len(c.messageHistory)
	}
}

func (c *Conversation) storedLocked() storedConversation {
	return storedConversation{
		ID:      c.id,
		Title:   c.titleLocked(),
		Titled:  c.title != "",
		Parent:  c.parent,
		Purpose: c.purpose,
		Model:   c.model,
		System:  c.system,
		Created: c.created,
		Updated: c.updated,

		Compactions: c.compactions,
		Usage:       c.usage,
	}
}

// stored returns what's saved of the conversation but its messages, if it's
// saved.
func (c *Conversation) stored() (storedConversation, bool) {
	c.lock.Lock()
	defer c.lock.Unlock()
	return c.storedLocked(), c.saved > 0
}

// SetSystem changes the system prompt.  It's an error once the conversation has
// messages.
func (c *Conversation) SetSystem(text string) error {
	c.lock.Lock()
	defer c.lock.Unlock()
	if c.startedLocked() {
		return errors.New("the system prompt can't change once the conversation has started")
	}
	c.system = text
	c.notifySubscribersLocked()
	return nil
}

// setModel changes the model that the next replies are from.
func (c *Conversation) setModel(ref ModelRef) error {
	c.lock.Lock()
	defer c.lock.Unlock()
	if c.pumping {
		return errors.New("the model can't change while it's replying")
	}
	if ref != c.model {
		// Its tokens are others.
		c.usage, c.lastReply, c.compactRetry = contextUsage{}, nil, 0
	}
	c.model = ref
	// What went wrong may have been the last model's fault.
	c.err = nil
	c.saveLocked()
	c.notifySummaryLocked()
	return nil
}

// notifySummaryLocked tells subscribers, and those of its summary.
func (c *Conversation) notifySummaryLocked() {
	c.notifySubscribersLocked()
	if c.onSummary != nil {
		c.onSummary()
	}
}

func (c *Conversation) notifySubscribersLocked() {
	close(c.changeChan)
	c.changeChan = make(chan struct{})
}

// Snapshot is the state of a Conversation at one moment.
type Snapshot struct {
	Model  ModelRef
	System string
	// Started is whether there are messages, so that System can't change.
	Started bool

	// Messages are the submitted messages, of which the first Settled won't
	// change.  After those is the reply being generated, if there is one.
	Messages []llm.Message
	Settled  int
	// Approvals are those of the calls that Messages are the results of, by
	// their indices, and Pending is the action that's waiting for one, if
	// there is one.
	Approvals map[int]*Approval
	Pending   *Approval
	// Queued are the messages to submit once the current reply is finished.
	Queued []llm.Message

	Pumping bool
	// Loading is whether the reply is waiting for its model, to load or to
	// finish others' replies.
	Loading bool
	// Context is how full the model's context is.  Compactions are those so
	// far, Compacting whether one is being made, and CompactErr why the last
	// one couldn't be.
	Context     ContextState
	Compactions []Compaction
	Compacting  bool
	CompactErr  error
	// Err is what the last Pump returned, if none is running.
	Err error
	// SaveErr is why the conversation couldn't be saved, if it couldn't.
	SaveErr error

	// Changed is closed when the Conversation next changes.
	Changed <-chan struct{}
}

// Snapshot returns the Conversation's state.
func (c *Conversation) Snapshot() Snapshot {
	c.lock.Lock()
	defer c.lock.Unlock()
	s := Snapshot{
		Model:     c.model,
		System:    c.system,
		Started:   c.startedLocked(),
		Loading:   c.loading,
		SaveErr:   c.saveErr,
		Messages:  slices.Clone(c.messageHistory),
		Settled:   len(c.messageHistory),
		Queued:    slices.Clone(c.unsubmittedMessages),
		Approvals: maps.Clone(c.approvals),
		Pending:   c.pending,
		Pumping:   c.pumping,
		Changed:   c.changeChan,

		Context:     c.contextLocked(),
		Compactions: c.compactions,
		Compacting:  c.compacting,
		CompactErr:  c.compactErr,
	}
	if c.partial != nil {
		s.Messages = append(s.Messages, *c.partial)
	}
	if !c.pumping {
		s.Err = c.err
	}
	return s
}

// AddUserMessage adds a message from the user, with images, which the
// model has to be able to see.
func (c *Conversation) AddUserMessage(content string, images ...llm.Image) {
	c.lock.Lock()
	defer c.lock.Unlock()
	c.unsubmittedMessages = append(c.unsubmittedMessages, llm.Message{
		Role:    llm.User,
		Content: content,
		Images:  images,
	})
	c.compactErr = nil
	c.updated = time.Now()
	if c.cancelTitle != nil {
		c.cancelTitle()
	}
	c.notifySummaryLocked()
}

// addResult adds a tool's result, and the approval of its call, if it needed
// one.
func (c *Conversation) addResult(msg llm.Message, a *Approval) {
	c.lock.Lock()
	defer c.lock.Unlock()
	if a != nil {
		c.approvals[len(c.messageHistory)] = a
	}
	c.messageHistory = append(c.messageHistory, msg)
	c.updated = time.Now()
	c.saveLocked()
	c.notifySummaryLocked()
}

// Pump handles multiple rounds of generation and tool calls.  It stops when
// more user input is necessary to drive the conversation forward.
//
// Only one Pump runs at a time: if one is already running, Pump returns
// at once, and the running one submits the new messages once the model has
// finished its current reply.  If there are no new messages, because a Pump
// that was running took them, it returns at once too.
//
// It also compacts the conversation when that's due, or asked for.
func (c *Conversation) Pump(ctx context.Context) (retErr error) {
	c.lock.Lock()
	if c.pumping || len(c.unsubmittedMessages) == 0 && c.compactAsk == nil {
		c.lock.Unlock()
		return nil
	}
	c.pumping = true
	ctx, c.cancel = context.WithCancel(ctx)
	c.lock.Unlock()
	// finishLocked ends this Pump, once: after it, another may start.
	finished := false
	finishLocked := func(err error) {
		if finished {
			return
		}
		finished = true
		c.cancel()
		c.pumping = false
		c.cancel = nil
		c.partial = nil
		c.err = err
		c.notifySummaryLocked()
	}
	defer func() {
		c.lock.Lock()
		defer c.lock.Unlock()
		finishLocked(retErr)
	}()

	// needReply is whether the model has something to reply to, and refit
	// whether the conversation was compacted since it didn't fit.
	needReply, refit := false, false
	for {
		// Put all currently-unsubmitted messages into the message history,
		// then take a snapshot of it for the inference call.
		c.lock.Lock()
		needReply = needReply || len(c.unsubmittedMessages) > 0
		c.messageHistory = append(c.messageHistory, c.unsubmittedMessages...)
		c.unsubmittedMessages = nil
		c.saveLocked()
		c.lock.Unlock()

		c.maybeCompact(ctx, false)
		if err := ctx.Err(); err != nil && needReply {
			return err
		}

		c.lock.Lock()
		if !needReply {
			// If the user hasn't added anything meanwhile, we're done.
			// Finish under the same lock, so that a message added after this
			// is pumped by its own Pump.  (Stopping the compaction isn't an
			// error: the reply is finished.)
			done := len(c.unsubmittedMessages) == 0 && c.compactAsk == nil
			if done {
				finishLocked(nil)
			}
			c.lock.Unlock()
			if done {
				return nil
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			continue
		}
		history := c.promptLocked(len(c.messageHistory))
		model := c.model
		c.partial = &llm.Message{Role: llm.Assistant}
		c.loading = true
		c.notifySummaryLocked()
		c.lock.Unlock()

		resp, b, err := c.generate(ctx, model, history, 0)
		c.lock.Lock()
		c.partial = nil
		c.loading = false
		if resp != nil {
			c.messageHistory = append(c.messageHistory, resp.Message)
			c.countLocked(resp)
			c.updated = time.Now()
			c.saveLocked()
		}
		c.notifySummaryLocked()
		c.lock.Unlock()
		if errors.Is(err, llm.ErrContextFull) && !refit {
			// There was more than it looked like.
			if refit = c.maybeCompact(ctx, true); refit {
				continue
			}
		}
		if err != nil {
			return fmt.Errorf("while generating a reply: %w", err)
		}
		refit = false

		for _, tc := range resp.Message.ToolCalls {
			c.addResult(c.callTool(ctx, b, tc))
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		needReply = len(resp.Message.ToolCalls) > 0
	}
}

// Pumping reports whether Pump is running.
func (c *Conversation) Pumping() bool {
	c.lock.Lock()
	defer c.lock.Unlock()
	return c.pumping
}

// Cancel stops the running Pump, if there is one: the reply so far is kept,
// and Pump returns the context's error.
func (c *Conversation) Cancel() {
	c.lock.Lock()
	defer c.lock.Unlock()
	if c.cancel != nil {
		c.cancel()
	}
}

// generate gets the model's reply to history, updating the partial reply as it
// streams in, if there is one.  It returns what it used, too, but for the model
// itself, which others may be using.  maxTokens, if it isn't 0, bounds the reply.
func (c *Conversation) generate(ctx context.Context, model ModelRef, history []llm.Message, maxTokens int) (*llm.ChatResponse, *backend, error) {
	b, release, err := c.models.acquire(ctx, model)
	if err != nil {
		return nil, nil, err
	}
	// Not while tools run, so that other conversations can have a turn.
	defer release()
	if c.configure != nil {
		c.configure(b)
	}
	specs, err := toolSpecs(b.tools)
	if err != nil {
		return nil, nil, err
	}
	c.lock.Lock()
	c.loading = false
	c.notifySubscribersLocked()
	c.lock.Unlock()

	updates := make(chan llm.Delta)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for d := range updates {
			c.lock.Lock()
			if c.partial != nil {
				c.partial.Thinking += d.Thinking
				c.partial.Content += d.Content
				c.notifySubscribersLocked()
			}
			c.lock.Unlock()
		}
	}()
	resp, err := b.chatter.Chat(ctx, &llm.ChatRequest{
		Messages:  history,
		Think:     b.opts.Think,
		Sampler:   b.opts.Sampler,
		MaxTokens: cmp.Or(maxTokens, b.opts.MaxTokens),
		Tools:     specs,
	}, updates)
	<-done
	return resp, b, err
}

// callTool runs a tool call, once it's approved, if it has to be, and returns
// its result as a message, and the approval.
func (c *Conversation) callTool(ctx context.Context, b *backend, tc llm.ToolCall) (llm.Message, *Approval) {
	result := llm.Message{
		Role:       llm.Tool,
		ToolCallID: tc.ID,
		ToolName:   tc.Name,
	}
	i := slices.IndexFunc(b.tools, func(t Tool) bool { return t.Describe().Name == tc.Name })
	if i < 0 {
		result.Content = "Error: unknown tool"
		return result, nil
	}
	tool, env := b.tools[i], c.env(b.vision)

	var approval *Approval
	if rt, ok := tool.(ReviewedTool); ok {
		action, err := rt.Review(env, tc.Arguments)
		if err != nil {
			result.Content = "Error: " + err.Error()
			return result, nil
		}
		if ctx.Err() == nil {
			approval = c.approve(ctx, tc.Name, action)
		}
		switch {
		case ctx.Err() != nil:
			result.Content = "Error: the user stopped this before it was done."
			return result, approval
		case approval.Decision != decisionAllowed:
			result.Content = "Error: the user denied this, so it wasn't done."
			return result, approval
		}
	}
	out, err := tool.Call(ctx, env, tc.Arguments)
	if err != nil {
		result.Content = "Error: " + err.Error()
		return result, approval
	}
	result.Content, result.Images = out.Text, out.Images
	return result, approval
}
