package main

import (
	"encoding/binary"
	"encoding/json/v2"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/ahmedtd/ml/models/llm"
	"go.etcd.io/bbolt"
	bolterrors "go.etcd.io/bbolt/errors"
)

// store keeps conversations in a BoltDB file.  Its values are JSON:
//
//   - In the bucket "conversations", a storedConversation, by ID.
//   - In the bucket "messages", a bucket for each conversation, by ID, of its
//     storedMessages, by their place in it (a big-endian uint64, so they're in
//     order).
//
// So adding a message doesn't write the ones before it again, which may have
// images, and listing conversations doesn't read any.
type store struct {
	db *bbolt.DB
}

var (
	conversationsBucket = []byte("conversations")
	messagesBucket      = []byte("messages")
)

type storedConversation struct {
	ID string `json:"id"`
	// Title is for lists.  It's the model's, if Titled, and otherwise the
	// start of the first message.
	Title  string `json:"title"`
	Titled bool   `json:"titled,omitzero"`
	// Parent is the conversation that this is a sub-conversation of, if it
	// is, and Purpose what it's for.
	Parent  string    `json:"parent,omitzero"`
	Purpose string    `json:"purpose,omitzero"`
	Model   ModelRef  `json:"model"`
	System  string    `json:"system"`
	Created time.Time `json:"created"`
	Updated time.Time `json:"updated"`

	Compactions []Compaction `json:"compactions,omitempty"`
	Usage       contextUsage `json:"usage,omitzero"`
}

type storedMessage struct {
	Role       llm.Role         `json:"role"`
	Content    string           `json:"content,omitzero"`
	Images     [][]byte         `json:"images,omitempty"` // in base64
	Thinking   string           `json:"thinking,omitzero"`
	ToolCalls  []storedToolCall `json:"toolCalls,omitempty"`
	ToolCallID string           `json:"toolCallId,omitzero"`
	ToolName   string           `json:"toolName,omitzero"`
	// Approval is that of the call that this is the result of, if it needed
	// one.
	Approval *Approval `json:"approval,omitempty"`
}

type storedToolCall struct {
	ID   string `json:"id,omitzero"`
	Name string `json:"name"`
	// Arguments are JSON, but as the model wrote them, which might be badly.
	Arguments string `json:"arguments"`
}

func toStored(m llm.Message) storedMessage {
	s := storedMessage{
		Role:       m.Role,
		Content:    m.Content,
		Thinking:   m.Thinking,
		ToolCallID: m.ToolCallID,
		ToolName:   m.ToolName,
	}
	for _, img := range m.Images {
		s.Images = append(s.Images, img)
	}
	for _, tc := range m.ToolCalls {
		s.ToolCalls = append(s.ToolCalls, storedToolCall{ID: tc.ID, Name: tc.Name, Arguments: string(tc.Arguments)})
	}
	return s
}

func (s storedMessage) message() llm.Message {
	m := llm.Message{
		Role:       s.Role,
		Content:    s.Content,
		Thinking:   s.Thinking,
		ToolCallID: s.ToolCallID,
		ToolName:   s.ToolName,
	}
	for _, img := range s.Images {
		m.Images = append(m.Images, img)
	}
	for _, tc := range s.ToolCalls {
		m.ToolCalls = append(m.ToolCalls, llm.ToolCall{ID: tc.ID, Name: tc.Name, Arguments: []byte(tc.Arguments)})
	}
	return m
}

// defaultDBPath is where conversations are saved by default.
func defaultDBPath() string {
	dir, err := os.UserConfigDir()
	if err != nil {
		return ""
	}
	return filepath.Join(dir, "coxswain", "conversations.db")
}

// openStore opens the store at path, creating it if there's none.
func openStore(path string) (*store, error) {
	if path == "" {
		return nil, errors.New("there's no place to save conversations by default; set -db")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	// Only one process can have it open.
	db, err := bbolt.Open(path, 0o600, &bbolt.Options{Timeout: time.Second})
	if errors.Is(err, bolterrors.ErrTimeout) {
		return nil, fmt.Errorf("%s is in use; is another coxswain running?  (-db chooses another file)", path)
	}
	if err != nil {
		return nil, fmt.Errorf("while opening %s: %w", path, err)
	}
	err = db.Update(func(tx *bbolt.Tx) error {
		for _, name := range [][]byte{conversationsBucket, messagesBucket} {
			if _, err := tx.CreateBucketIfNotExists(name); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		db.Close()
		return nil, err
	}
	return &store{db: db}, nil
}

func (s *store) close() error { return s.db.Close() }

func messageKey(i int) []byte { return binary.BigEndian.AppendUint64(nil, uint64(i)) }

// save writes a conversation, and its messages from the one at index first
// on.  Those before it must have been saved already.  approvals are those of
// messages, by their indices.
func (s *store) save(c storedConversation, first int, msgs []llm.Message, approvals map[int]*Approval) error {
	return s.db.Update(func(tx *bbolt.Tx) error {
		v, err := json.Marshal(c)
		if err != nil {
			return err
		}
		if err := tx.Bucket(conversationsBucket).Put([]byte(c.ID), v); err != nil {
			return err
		}
		b, err := tx.Bucket(messagesBucket).CreateBucketIfNotExists([]byte(c.ID))
		if err != nil {
			return err
		}
		for i, m := range msgs {
			sm := toStored(m)
			sm.Approval = approvals[first+i]
			v, err := json.Marshal(sm)
			if err != nil {
				return err
			}
			if err := b.Put(messageKey(first+i), v); err != nil {
				return err
			}
		}
		return nil
	})
}

// list returns the saved conversations, without their messages.
func (s *store) list() ([]storedConversation, error) {
	var out []storedConversation
	err := s.db.View(func(tx *bbolt.Tx) error {
		return tx.Bucket(conversationsBucket).ForEach(func(k, v []byte) error {
			var c storedConversation
			if err := json.Unmarshal(v, &c); err != nil {
				return fmt.Errorf("conversation %s: %w", k, err)
			}
			out = append(out, c)
			return nil
		})
	})
	return out, err
}

// messages returns a conversation's messages, and their approvals.
func (s *store) messages(id string) ([]llm.Message, map[int]*Approval, error) {
	var out []llm.Message
	approvals := map[int]*Approval{}
	err := s.db.View(func(tx *bbolt.Tx) error {
		b := tx.Bucket(messagesBucket).Bucket([]byte(id))
		if b == nil {
			return nil
		}
		return b.ForEach(func(k, v []byte) error {
			var m storedMessage
			if err := json.Unmarshal(v, &m); err != nil {
				return fmt.Errorf("conversation %s, message %x: %w", id, k, err)
			}
			if m.Approval != nil {
				approvals[len(out)] = m.Approval
			}
			out = append(out, m.message())
			return nil
		})
	})
	return out, approvals, err
}
