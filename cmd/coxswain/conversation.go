package main

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"fmt"
	"io"
	"net/http"
	"slices"
	"sync"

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

// ConversationOptions are the settings of each request a Conversation makes.
type ConversationOptions struct {
	Think     bool
	Sampler   llm.Sampler
	MaxTokens int
}

type Conversation struct {
	chatter llm.Chatter
	opts    ConversationOptions
	tools   []Tool

	// Lock guards access to all fields below.
	lock sync.Mutex

	messageHistory      []llm.Message
	unsubmittedMessages []llm.Message

	// partial is the reply that is being generated, if one is.
	partial *llm.Message

	// pumping is whether Pump is running, and cancel cancels it.
	pumping bool
	cancel  context.CancelFunc

	// err is what the last Pump to finish returned.
	err error

	changeChan chan struct{}
}

func NewConversation(chatter llm.Chatter, opts ConversationOptions, tools []Tool) *Conversation {
	return &Conversation{
		chatter:    chatter,
		opts:       opts,
		changeChan: make(chan struct{}),
		tools:      tools,
	}
}

// WaitForChange blocks until an event has happened.
func (c *Conversation) WaitForChange() {
	c.lock.Lock()
	waitChan := c.changeChan
	c.lock.Unlock()

	<-waitChan
}

func (c *Conversation) notifySubscribersLocked() {
	close(c.changeChan)
	c.changeChan = make(chan struct{})
}

// Snapshot is the state of a Conversation at one moment.
type Snapshot struct {
	// Messages are the submitted messages, of which the first Settled won't
	// change.  After those is the reply being generated, if there is one.
	Messages []llm.Message
	Settled  int
	// Queued are the messages to submit once the current reply is finished.
	Queued []llm.Message

	Pumping bool
	// Err is what the last Pump returned, if none is running.
	Err error

	// Changed is closed when the Conversation next changes.
	Changed <-chan struct{}
}

// Snapshot returns the Conversation's state.
func (c *Conversation) Snapshot() Snapshot {
	c.lock.Lock()
	defer c.lock.Unlock()
	s := Snapshot{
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

// MessageHistory returns a copy of the submitted messages, followed by the
// reply being generated, if there is one.
func (c *Conversation) MessageHistory() []llm.Message {
	c.lock.Lock()
	defer c.lock.Unlock()
	history := slices.Clone(c.messageHistory)
	if c.partial != nil {
		history = append(history, *c.partial)
	}
	return history
}

func (c *Conversation) AddSystemMessage(content string) {
	c.lock.Lock()
	defer c.lock.Unlock()
	c.unsubmittedMessages = append(c.unsubmittedMessages, llm.Message{
		Role:    llm.System,
		Content: content,
	})
	c.notifySubscribersLocked()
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
	c.notifySubscribersLocked()
}

func (c *Conversation) addMessage(msg llm.Message) {
	c.lock.Lock()
	defer c.lock.Unlock()
	c.messageHistory = append(c.messageHistory, msg)
	c.notifySubscribersLocked()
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
		c.notifySubscribersLocked()
	}
	defer func() {
		c.lock.Lock()
		defer c.lock.Unlock()
		finishLocked(retErr)
	}()

	toolSpecs, err := toolSpecs(c.tools)
	if err != nil {
		return err
	}

	for {
		// Put all currently-unsubmitted messages into the message history,
		// then take a snapshot of it for the inference call.
		c.lock.Lock()
		c.messageHistory = append(c.messageHistory, c.unsubmittedMessages...)
		c.unsubmittedMessages = nil
		history := slices.Clone(c.messageHistory)
		c.partial = &llm.Message{Role: llm.Assistant}
		c.notifySubscribersLocked()
		c.lock.Unlock()

		resp, err := c.generate(ctx, &llm.ChatRequest{
			Messages:  history,
			Think:     c.opts.Think,
			Sampler:   c.opts.Sampler,
			MaxTokens: c.opts.MaxTokens,
			Tools:     toolSpecs,
		})
		c.lock.Lock()
		c.partial = nil
		if resp != nil {
			c.messageHistory = append(c.messageHistory, resp.Message)
		}
		c.notifySubscribersLocked()
		c.lock.Unlock()
		if err != nil {
			return fmt.Errorf("while generating a reply: %w", err)
		}

		for _, tc := range resp.Message.ToolCalls {
			c.addMessage(c.callTool(ctx, tc))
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

// generate runs one request, updating the partial reply as it streams in.
func (c *Conversation) generate(ctx context.Context, req *llm.ChatRequest) (*llm.ChatResponse, error) {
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
	resp, err := c.chatter.Chat(ctx, req, updates)
	<-done
	return resp, err
}

// callTool runs a tool call, and returns its result as a message.
func (c *Conversation) callTool(ctx context.Context, tc llm.ToolCall) llm.Message {
	result := llm.Message{
		Role:       llm.Tool,
		ToolCallID: tc.ID,
		ToolName:   tc.Name,
	}

	var chosenTool Tool
	for _, tool := range c.tools {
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
