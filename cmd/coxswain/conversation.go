package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/google/jsonschema-go/jsonschema"
)

type Tool interface {
	Describe() *ToolDescription
	Call(context.Context, []byte) ([]byte, error)
}

type ToolDescription struct {
	Name         string
	Description  string
	InputSchema  *jsonschema.Schema
	OutputSchema *jsonschema.Schema
}

type HTTPToolInput struct {
	Method   string `json:"method,omitempty"`
	URL      string `json:"url,omitempty"`
	TextBody string `json:"textBody,omitempty"`
}

type HTTPToolOutput struct {
	Status   string `json:"status,omitempty"`
	MIMEType string
	TextBody string `json:"textBody,omitempty"`
}

type HTTPTool struct {
}

var _ Tool = (*HTTPTool)(nil)

const HTTPToolDescription = `Make arbitrary HTTP requests.

Using this tool may have consequences in the external world.  If you are making
an HTTP request that isn't directly in response to the user explicitly prompting
you to make a request, please take a moment and evaluate the level of risk.  Read
requests (GET, HEAD) are generally less risky than write requests (POST, PUT, etc).
If you feel that the request is risky, please confirm with the user before
proceeding.

Input fields:
* method: The HTTP method.  GET, QUERY, and HEAD are read requests.  POST, PUT,
  and DELETE are write requests.
* url: The URL to make the request to.
* textBody: A JSON string with the request body to send 

Output may be an error string, if some form of system-level failure occurs
while making the request.  Otherwise, the response will be a JSON object
with the following fields:
* status: The HTTP status code from the server.
* mimeType: The HTTP mime-type returned from the server.
* textBody: A string containing the response body from the server.  If the
  response was not textual, this may be mangled.
`

func (t *HTTPTool) Describe() *ToolDescription {
	inSchema, err := jsonschema.For[HTTPToolInput](&jsonschema.ForOptions{})
	if err != nil {
		panic("error getting schema: " + err.Error())
	}

	outSchema, err := jsonschema.For[HTTPToolOutput](&jsonschema.ForOptions{})
	if err != nil {
		panic("error getting schema: " + err.Error())
	}

	return &ToolDescription{
		Name:         "httprequest",
		Description:  HTTPToolDescription,
		InputSchema:  inSchema,
		OutputSchema: outSchema,
	}
}

func (t *HTTPTool) Call(ctx context.Context, inputBytes []byte) ([]byte, error) {
	input := &HTTPToolInput{}
	if err := json.Unmarshal(inputBytes, &input); err != nil {
		return nil, fmt.Errorf("while unmarshaling tool input: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, input.Method, input.URL, bytes.NewBufferString(input.TextBody))
	if err != nil {
		return nil, fmt.Errorf("while creating net/http.Request: %w", err)
	}
	req.Header.Set("User-Agent", "CoxswainBot/0.0 (https://row-major.net/)")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("while making request: %w", err)
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("while reading response body: %w", err)
	}

	output := &HTTPToolOutput{
		Status:   resp.Status,
		MIMEType: resp.Header.Get("Content-Type"),
		TextBody: string(bodyBytes),
	}
	outputBytes, err := json.Marshal(output)
	if err != nil {
		return nil, fmt.Errorf("while marshaling tool output: %w", err)
	}

	return outputBytes, nil
}

func toolSpecs(tools []Tool) ([]llm.ToolSpec, error) {
	var specs []llm.ToolSpec
	for _, tool := range tools {
		info := tool.Describe()
		params, err := json.Marshal(info.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("while marshaling input schema of tool %s: %w", info.Name, err)
		}
		specs = append(specs, llm.ToolSpec{
			Name:        info.Name,
			Description: info.Description,
			Parameters:  params,
		})
	}
	return specs, nil
}

// indentJSON returns v with indentation, for people.
func indentJSON(v jsontext.Value) string {
	v = v.Clone()
	if err := v.Indent(); err != nil {
		return string(v)
	}
	return string(v)
}

// ConversationOptions are the settings of each request a Conversation makes.
type ConversationOptions struct {
	Think     bool
	Sampler   llm.Sampler
	MaxTokens int
}

// defaultSystemPrompt is the system prompt of new conversations, until the user
// edits it.
const defaultSystemPrompt = `You are Coxswain, a helpful assistant.  Answer directly and concisely, and say so when you aren't sure of something.

If you have tools, use them when they would help, and base your answer on what they return.`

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

	// saved is how many messages of messageHistory are in the store, and
	// saveErr the error of the last save.
	saved   int
	saveErr error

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
		created:        c.Created,
		models:         models,
		model:          c.Model,
		system:         c.System,
		updated:        c.Updated,
		messageHistory: msgs,
		saved:          len(msgs),
		changeChan:     make(chan struct{}),
	}
}

// ScratchDir is a directory for the conversation's temporary files, which
// exists once the user has sent a message.  A sub-conversation's is its
// parent's.
func (c *Conversation) ScratchDir() string {
	return filepath.Join("/tmp", "coxswain-"+cmp.Or(c.parent, c.id))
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
	}
}

// untouched reports whether it's as a new conversation with this model is.
func (c *Conversation) untouched(model ModelRef) bool {
	c.lock.Lock()
	defer c.lock.Unlock()
	return !c.startedLocked() && c.system == defaultSystemPrompt && c.model == model
}

// saveLocked saves what has changed, if the conversation has messages.
func (c *Conversation) saveLocked() {
	if c.store == nil || len(c.messageHistory) == 0 {
		return
	}
	c.saveErr = c.store.save(c.storedLocked(), c.saved, c.messageHistory[c.saved:])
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
	// Queued are the messages to submit once the current reply is finished.
	Queued []llm.Message

	Pumping bool
	// Loading is whether the reply is waiting for its model, to load or to
	// finish others' replies.
	Loading bool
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
		Model:    c.model,
		System:   c.system,
		Started:  c.startedLocked(),
		Loading:  c.loading,
		SaveErr:  c.saveErr,
		Messages: slices.Clone(c.messageHistory),
		Settled:  len(c.messageHistory),
		Queued:   slices.Clone(c.unsubmittedMessages),
		Pumping:  c.pumping,
		Changed:  c.changeChan,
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
	c.updated = time.Now()
	if c.cancelTitle != nil {
		c.cancelTitle()
	}
	c.notifySummaryLocked()
}

func (c *Conversation) addMessage(msg llm.Message) {
	c.lock.Lock()
	defer c.lock.Unlock()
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
func (c *Conversation) Pump(ctx context.Context) (retErr error) {
	c.lock.Lock()
	if c.pumping || len(c.unsubmittedMessages) == 0 {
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

	for {
		// Put all currently-unsubmitted messages into the message history,
		// then take a snapshot of it for the inference call.
		c.lock.Lock()
		c.messageHistory = append(c.messageHistory, c.unsubmittedMessages...)
		c.unsubmittedMessages = nil
		c.saveLocked()
		var history []llm.Message
		if strings.TrimSpace(c.system) != "" {
			history = append(history, llm.Message{Role: llm.System, Content: c.system})
		}
		history = append(history, c.messageHistory...)
		model := c.model
		c.partial = &llm.Message{Role: llm.Assistant}
		c.loading = true
		c.notifySummaryLocked()
		c.lock.Unlock()

		resp, tools, err := c.generate(ctx, model, history)
		c.lock.Lock()
		c.partial = nil
		c.loading = false
		if resp != nil {
			c.messageHistory = append(c.messageHistory, resp.Message)
			c.updated = time.Now()
			c.saveLocked()
		}
		c.notifySummaryLocked()
		c.lock.Unlock()
		if err != nil {
			return fmt.Errorf("while generating a reply: %w", err)
		}

		for _, tc := range resp.Message.ToolCalls {
			c.addMessage(callTool(ctx, tools, tc))
		}
		if err := ctx.Err(); err != nil {
			return err
		}

		// If the model didn't emit any tool calls, and the user didn't add
		// any messages meanwhile, we're done.  Finish under the same lock, so
		// that a message added after this is pumped by its own Pump.
		c.lock.Lock()
		done := len(resp.Message.ToolCalls) == 0 && len(c.unsubmittedMessages) == 0
		if done {
			finishLocked(nil)
		}
		c.lock.Unlock()
		if done {
			return nil
		}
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
// streams in.  It returns the tools that the model might have called, too.
func (c *Conversation) generate(ctx context.Context, model ModelRef, history []llm.Message) (*llm.ChatResponse, []Tool, error) {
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
			c.partial.Thinking += d.Thinking
			c.partial.Content += d.Content
			c.notifySubscribersLocked()
			c.lock.Unlock()
		}
	}()
	resp, err := b.chatter.Chat(ctx, &llm.ChatRequest{
		Messages:  history,
		Think:     b.opts.Think,
		Sampler:   b.opts.Sampler,
		MaxTokens: b.opts.MaxTokens,
		Tools:     specs,
	}, updates)
	<-done
	return resp, b.tools, err
}

// callTool runs a tool call, and returns its result as a message.
func callTool(ctx context.Context, tools []Tool, tc llm.ToolCall) llm.Message {
	result := llm.Message{
		Role:       llm.Tool,
		ToolCallID: tc.ID,
		ToolName:   tc.Name,
	}

	var chosenTool Tool
	for _, tool := range tools {
		if tool.Describe().Name == tc.Name {
			chosenTool = tool
			break
		}
	}
	if chosenTool == nil {
		result.Content = "Error: unknown tool"
		return result
	}

	outputBytes, err := chosenTool.Call(ctx, tc.Arguments)
	if err != nil {
		result.Content = "Error while calling tool " + tc.Name + ": " + err.Error()
		return result
	}
	result.Content = string(outputBytes)
	return result
}
