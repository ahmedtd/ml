package llm

import (
	"context"
	"errors"
	"time"
)

// Role is who wrote a message in a chat.
type Role string

const (
	System    Role = "system"
	User      Role = "user"
	Assistant Role = "assistant"
)

// Message is one message of a chat.
type Message struct {
	Role    Role
	Content string
	// Thinking is an assistant's reasoning before its Content. As the
	// models' chat templates do, it's only shown to the model again for
	// messages after the last from the user, such as those of a reply that
	// is being continued; otherwise it is dropped from the chat.
	Thinking string
}

// ChatRequest asks for the next message of a chat.
type ChatRequest struct {
	// Messages are the chat so far, oldest first. The reply follows them.
	Messages []Message
	// Think lets the model reason before it answers.
	Think bool
	// Sampler chooses each token of the reply.
	Sampler Sampler
	// MaxTokens is the most tokens in the reply, including its reasoning;
	// 0 means as many as fit in the context.
	MaxTokens int
}

// Delta is more of a reply, as it's generated: text to add to the reply's
// Thinking or Content. Each is valid UTF-8, and one of them is empty.
type Delta struct {
	Thinking string
	Content  string
}

// DoneReason says why a reply ended.
type DoneReason string

const (
	// DoneStop is a reply that the model ended.
	DoneStop DoneReason = "stop"
	// DoneLength is a reply cut off at ChatRequest.MaxTokens.
	DoneLength DoneReason = "length"
	// DoneContext is a reply cut off because the context is full.
	DoneContext DoneReason = "context"
)

// ChatResponse is a whole reply.
type ChatResponse struct {
	// Message is the reply, with Role Assistant. Its Thinking and Content
	// are the concatenation of the Deltas.
	Message    Message
	DoneReason DoneReason

	// PromptTokens is the number of tokens in the chat before the reply,
	// of which PromptEvaluated weren't already in the model's context from
	// an earlier request, and were run through the model in PromptDuration.
	PromptTokens, PromptEvaluated int
	PromptDuration                time.Duration
	// ReplyTokens were generated in ReplyDuration.
	ReplyTokens   int
	ReplyDuration time.Duration
}

// Chatter is a language model that replies to chats.
type Chatter interface {
	// Chat generates the next message of a chat. If updates isn't nil, it
	// sends each Delta of the reply on it as the reply is generated, and
	// closes it before returning, whether or not there was an error.
	//
	// It returns when the reply is done or ctx is cancelled. A Chatter
	// may handle one request at a time, so its caller must receive from
	// updates promptly, or cancel ctx.
	Chat(ctx context.Context, req *ChatRequest, updates chan<- Delta) (*ChatResponse, error)
}

// ErrContextFull is returned when the chat doesn't fit in the model's
// context.
var ErrContextFull = errors.New("llm: the chat is too long for the model's context")
