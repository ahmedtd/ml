package main

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"fmt"
	"io"
	"net/http"
	"sync"

	"github.com/ahmedtd/ml/internal/ptr"
	"github.com/google/jsonschema-go/jsonschema"
	olapi "github.com/ollama/ollama/api"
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

func convertTools(tools []Tool) []olapi.Tool {
	var olapiTools []olapi.Tool

	for _, tool := range tools {
		info := tool.Describe()

		olapiProperties := olapi.NewToolPropertiesMap()
		for k, v := range info.InputSchema.Properties {
			olapiProperties.Set(k, convertToolProperty(v))
		}

		olapiTool := olapi.Tool{
			Type: "function",
			Function: olapi.ToolFunction{
				Name:        info.Name,
				Description: info.Description,
				Parameters: olapi.ToolFunctionParameters{
					Type:       info.InputSchema.Type,
					Defs:       info.InputSchema.Defs,
					Items:      info.InputSchema.Items,
					Required:   info.InputSchema.Required,
					Properties: olapiProperties,
				},
			},
		}

		olapiTools = append(olapiTools, olapiTool)
	}

	return olapiTools
}

func convertToolProperty(schema *jsonschema.Schema) olapi.ToolProperty {
	var olapiType []string
	if schema.Type != "" {
		olapiType = []string{schema.Type}
	} else {
		olapiType = schema.Types
	}

	var olapiAnyOf []olapi.ToolProperty
	for _, v := range schema.AnyOf {
		olapiAnyOf = append(olapiAnyOf, convertToolProperty(v))
	}

	olapiProperties := olapi.NewToolPropertiesMap()
	for k, v := range schema.Properties {
		olapiProperties.Set(k, convertToolProperty(v))
	}

	return olapi.ToolProperty{
		Type:        olapiType,
		AnyOf:       olapiAnyOf,
		Items:       schema.Items,
		Description: schema.Description,
		Enum:        schema.Enum,
		Properties:  olapiProperties,
	}
}

type Conversation struct {
	// Lock guards access to all fields once the conversation is initialized.
	lock sync.Mutex

	model string

	messageHistory      []olapi.Message
	unsubmittedMessages []olapi.Message

	changeChan chan struct{}

	client *olapi.Client

	tools []Tool
}

func NewConversation(olClient *olapi.Client, model string, tools []Tool) *Conversation {
	return &Conversation{
		model:      model,
		client:     olClient,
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

func (c *Conversation) MessageHistory() []olapi.Message {
	c.lock.Lock()
	defer c.lock.Unlock()
	return c.messageHistory[:]
}

func (c *Conversation) AddSystemMessage(content string) {
	c.lock.Lock()
	defer c.lock.Unlock()
	c.unsubmittedMessages = append(c.unsubmittedMessages, olapi.Message{
		Role:    "system",
		Content: content,
	})
	c.notifySubscribersLocked()
}

func (c *Conversation) AddUserMessage(content string) {
	c.lock.Lock()
	defer c.lock.Unlock()
	c.unsubmittedMessages = append(c.unsubmittedMessages, olapi.Message{
		Role:    "user",
		Content: content,
	})
	c.notifySubscribersLocked()
}

func (c *Conversation) addMessage(msg olapi.Message) {
	c.lock.Lock()
	defer c.lock.Unlock()
	c.messageHistory = append(c.messageHistory, msg)
	c.notifySubscribersLocked()
}

// Pump handles multiple rounds of generation and tool calls.  It stops when
// more user input is necessary to drive the conversation forward.
func (c *Conversation) Pump(ctx context.Context, streaming bool) error {
	// Put all currently-unsubmitted messages into the message history, then
	// start the inference call.
	func() {
		c.lock.Lock()
		defer c.lock.Unlock()
		c.messageHistory = append(c.messageHistory, c.unsubmittedMessages...)
		c.unsubmittedMessages = nil
		c.notifySubscribersLocked()
	}()

	toolDescriptions := convertTools(c.tools)

	pendingToolCalls := []*PendingToolCall{}

	for {
		chatReq := &olapi.ChatRequest{
			Model:    c.model,
			Messages: c.messageHistory,
			Tools:    toolDescriptions,
			Stream:   ptr.To(streaming),
		}
		err := c.client.Chat(ctx, chatReq, func(resp olapi.ChatResponse) error {
			c.addMessage(resp.Message)

			switch resp.Message.Role {
			case "assistant":
				if len(resp.Message.ToolCalls) != 0 {
					for _, tc := range resp.Message.ToolCalls {
						pendingToolCalls = append(pendingToolCalls, &PendingToolCall{
							ID:   tc.ID,
							Name: tc.Function.Name,
							Args: tc.Function.Arguments.ToMap(),
						})
					}
				}
			}

			return nil
		})
		if err != nil {
			return fmt.Errorf("while calling olClient.Chat: %w", err)
		}

		// If the model didn't emit any tool calls, we're done.
		if len(pendingToolCalls) == 0 {
			break
		}

		// If the model emitted tool calls, handle them, then ask the model for
		// more generation.

		for _, tc := range pendingToolCalls {
			var chosenTool Tool
			for _, tool := range c.tools {
				desc := tool.Describe()
				if tc.Name == desc.Name {
					chosenTool = tool
					break
				}
			}

			if chosenTool == nil {
				c.addMessage(olapi.Message{
					Role:       "tool",
					ToolCallID: tc.ID,
					ToolName:   tc.Name,
					Content:    "Error: unknown tool",
				})
				continue
			}

			// TODO: This is ridiculous.  Rewrite the ollama client so that it
			// uses jsontext.Value to represent the input parameters.
			inputBytes, err := json.Marshal(tc.Args)
			if err != nil {
				return fmt.Errorf("while marshaling input args: %w", err)
			}
			outputBytes, err := chosenTool.Call(ctx, inputBytes)
			if err != nil {
				c.addMessage(olapi.Message{
					Role:       "tool",
					ToolCallID: tc.ID,
					ToolName:   tc.Name,
					Content:    "Error while calling tool " + tc.Name + ": " + err.Error(),
				})
			} else {
				c.addMessage(olapi.Message{
					Role:       "tool",
					ToolCallID: tc.ID,
					ToolName:   tc.Name,
					Content:    string(outputBytes),
				})
			}

		}
		pendingToolCalls = []*PendingToolCall{}

	}

	return nil
}

type PendingToolCall struct {
	ID   string
	Name string
	Args map[string]any
}
