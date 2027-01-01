// Package ollamachat is an llm.Chatter that chats through an Ollama server's
// API, rather than running a model itself.
package ollamachat

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/ahmedtd/ml/internal/ptr"
	"github.com/ahmedtd/ml/models/llm"
	olapi "github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

// Chatter chats with one of an Ollama server's models.
//
// The request's Sampler is sent as Ollama's options, except for its Rand,
// which Ollama can't use: the server chooses its own seed.
type Chatter struct {
	client *olapi.Client
	model  string
}

var _ llm.Chatter = (*Chatter)(nil)

// New returns a Chatter for the model with this name on client's server,
// such as "gemma4:12b".
func New(client *olapi.Client, model string) *Chatter {
	return &Chatter{client: client, model: model}
}

// Info is what a model supports, and how it samples by default.
type Info struct {
	// Sampler is the model's sampling as Ollama runs it by default: the
	// parameters of its Modelfile, over Ollama's defaults.
	Sampler llm.Sampler
	// Thinking is whether the model can reason before it answers. Ollama
	// refuses requests with Think for a model that can't.
	Thinking bool
	// Tools is whether the model can call tools.
	Tools bool
	// Vision is whether the model can see images (see llm.Message.Images).
	Vision bool
	// MaxContext is the most tokens in a chat, as the server has loaded the
	// model, or 0 if it hasn't.
	MaxContext int
}

// Info asks the server about the model.
func (c *Chatter) Info(ctx context.Context) (*Info, error) {
	resp, err := c.client.Show(ctx, &olapi.ShowRequest{Model: c.model})
	if err != nil {
		return nil, fmt.Errorf("ollamachat: showing %s: %w", c.model, err)
	}
	s, err := parseSampler(resp.Parameters)
	if err != nil {
		return nil, err
	}
	// An older server may not say.
	maxContext := 0
	if running, err := c.client.ListRunning(ctx); err == nil {
		for _, m := range running.Models {
			if m.Name == c.model || m.Name == c.model+":latest" {
				maxContext = m.ContextLength
			}
		}
	}
	return &Info{
		MaxContext: maxContext,
		Sampler:    s,
		Thinking:   slices.Contains(resp.Capabilities, model.CapabilityThinking),
		Tools:      slices.Contains(resp.Capabilities, model.CapabilityTools),
		Vision:     slices.Contains(resp.Capabilities, model.CapabilityVision),
	}, nil
}

// parseSampler reads sampling from a model's parameters as Ollama shows
// them: a line each, the name then the value.
func parseSampler(params string) (llm.Sampler, error) {
	d := olapi.DefaultOptions()
	s := llm.Sampler{
		Temperature:   float64(d.Temperature),
		TopK:          d.TopK,
		TopP:          float64(d.TopP),
		RepeatPenalty: float64(d.RepeatPenalty),
	}
	lastN := d.RepeatLastN
	for line := range strings.Lines(params) {
		name, value, ok := strings.Cut(strings.TrimSpace(line), " ")
		if !ok {
			continue
		}
		value = strings.TrimSpace(value)
		var err error
		switch name {
		case "temperature":
			s.Temperature, err = strconv.ParseFloat(value, 64)
		case "top_k":
			s.TopK, err = strconv.Atoi(value)
		case "top_p":
			s.TopP, err = strconv.ParseFloat(value, 64)
		case "repeat_penalty":
			s.RepeatPenalty, err = strconv.ParseFloat(value, 64)
		case "repeat_last_n":
			lastN, err = strconv.Atoi(value)
		}
		if err != nil {
			return llm.Sampler{}, fmt.Errorf("ollamachat: parameter %s: %w", name, err)
		}
	}
	switch {
	case lastN == 0: // Ollama doesn't penalize repeats then.
		s.RepeatPenalty = 0
	case lastN < 0: // the whole context, as llm.Sampler has it.
		s.RepeatLastN = -1
	default:
		s.RepeatLastN = lastN
	}
	return s, nil
}

// options returns the request's sampling and length as Ollama's options.
// Zeros are sent too, as they mean something to llm.Sampler: a temperature
// of 0 is greedy, say, not Ollama's default.
func options(req *llm.ChatRequest) map[string]any {
	s := req.Sampler
	opts := map[string]any{
		"temperature": s.Temperature,
		"top_k":       s.TopK,
		"top_p":       s.TopP,
	}
	if s.TopP <= 0 || s.TopP >= 1 {
		opts["top_p"] = 1.0
	}
	if s.RepeatPenalty > 1 {
		opts["repeat_penalty"] = s.RepeatPenalty
		switch {
		case s.RepeatLastN == 0:
			opts["repeat_last_n"] = 64
		case s.RepeatLastN < 0:
			opts["repeat_last_n"] = -1
		default:
			opts["repeat_last_n"] = s.RepeatLastN
		}
	} else {
		opts["repeat_penalty"] = 1.0
	}
	if req.MaxTokens > 0 {
		opts["num_predict"] = req.MaxTokens
	}
	return opts
}

func toOllama(req *llm.ChatRequest) ([]olapi.Message, olapi.Tools, error) {
	var msgs []olapi.Message
	for _, m := range req.Messages {
		om := olapi.Message{
			Role:       string(m.Role),
			Content:    m.Content,
			Thinking:   m.Thinking,
			ToolCallID: m.ToolCallID,
			ToolName:   m.ToolName,
		}
		for _, img := range m.Images {
			om.Images = append(om.Images, olapi.ImageData(img))
		}
		for i, tc := range m.ToolCalls {
			args := olapi.NewToolCallFunctionArguments()
			if len(tc.Arguments) != 0 {
				if err := json.Unmarshal(tc.Arguments, &args); err != nil {
					return nil, nil, fmt.Errorf("ollamachat: arguments of call of %s: %w", tc.Name, err)
				}
			}
			om.ToolCalls = append(om.ToolCalls, olapi.ToolCall{
				ID: tc.ID,
				Function: olapi.ToolCallFunction{
					Index:     i,
					Name:      tc.Name,
					Arguments: args,
				},
			})
		}
		msgs = append(msgs, om)
	}
	var tools olapi.Tools
	for _, t := range req.Tools {
		ot := olapi.Tool{
			Type: "function",
			Function: olapi.ToolFunction{
				Name:        t.Name,
				Description: t.Description,
			},
		}
		if len(t.Parameters) != 0 {
			if err := json.Unmarshal(t.Parameters, &ot.Function.Parameters); err != nil {
				return nil, nil, fmt.Errorf("ollamachat: parameters of tool %s: %w", t.Name, err)
			}
		}
		tools = append(tools, ot)
	}
	return msgs, tools, nil
}

func fromOllama(tc olapi.ToolCall) (llm.ToolCall, error) {
	args, err := json.Marshal(tc.Function.Arguments)
	if err != nil {
		return llm.ToolCall{}, fmt.Errorf("ollamachat: arguments of call of %s: %w", tc.Function.Name, err)
	}
	return llm.ToolCall{ID: tc.ID, Name: tc.Function.Name, Arguments: args}, nil
}

// Chat implements llm.Chatter. If ctx is cancelled during the reply, it
// returns the reply so far, as well as the error.
func (c *Chatter) Chat(ctx context.Context, req *llm.ChatRequest, updates chan<- llm.Delta) (*llm.ChatResponse, error) {
	if updates != nil {
		defer close(updates)
	}
	msgs, tools, err := toOllama(req)
	if err != nil {
		return nil, err
	}
	send := func(d llm.Delta) error {
		if d == (llm.Delta{}) || updates == nil {
			return nil
		}
		select {
		case updates <- d:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	resp := &llm.ChatResponse{Message: llm.Message{Role: llm.Assistant}}
	var thinking, content strings.Builder
	err = c.client.Chat(ctx, &olapi.ChatRequest{
		Model:    c.model,
		Messages: msgs,
		Tools:    tools,
		Stream:   ptr.To(true),
		Options:  options(req),
		Think:    &olapi.ThinkValue{Value: req.Think},
	}, func(r olapi.ChatResponse) error {
		thinking.WriteString(r.Message.Thinking)
		content.WriteString(r.Message.Content)
		for _, otc := range r.Message.ToolCalls {
			tc, err := fromOllama(otc)
			if err != nil {
				return err
			}
			resp.Message.ToolCalls = append(resp.Message.ToolCalls, tc)
		}
		if r.Done {
			switch r.DoneReason {
			case "stop":
				resp.DoneReason = llm.DoneStop
			case "length":
				resp.DoneReason = llm.DoneLength
			default:
				resp.DoneReason = llm.DoneReason(r.DoneReason)
			}
			m := r.Metrics
			resp.PromptTokens = m.PromptEvalCount
			resp.PromptEvaluated = m.PromptEvalCount
			if m.PromptEvalCachedCount != nil {
				resp.PromptEvaluated -= min(max(0, *m.PromptEvalCachedCount), m.PromptEvalCount)
			}
			resp.PromptDuration = m.PromptEvalDuration
			resp.ReplyTokens = m.EvalCount
			resp.ReplyDuration = m.EvalDuration
		}
		if err := send(llm.Delta{Thinking: r.Message.Thinking}); err != nil {
			return err
		}
		return send(llm.Delta{Content: r.Message.Content})
	})
	resp.Message.Thinking = thinking.String()
	resp.Message.Content = content.String()
	if err != nil {
		if ctx.Err() != nil {
			return resp, ctx.Err()
		}
		return nil, fmt.Errorf("ollamachat: %w", err)
	}
	return resp, nil
}
