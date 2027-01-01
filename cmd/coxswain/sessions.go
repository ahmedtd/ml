package main

import (
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"uuid"

	"github.com/ahmedtd/ml/models/llm"
)

// sessionFlags are the flags of every user interface.
type sessionFlags struct {
	models modelFlags
	db     string
	dir    string
}

func (c *sessionFlags) SetFlags(f *flag.FlagSet) {
	c.models.SetFlags(f)
	f.StringVar(&c.db, "db", defaultDBPath(), "the BoltDB file that conversations are saved in")
	f.StringVar(&c.dir, "dir", ".", "new conversations' working directory, where their tools work")
}

// open returns the Sessions that the flags describe.  They must be closed.
func (c *sessionFlags) open() (*Sessions, error) {
	ref, err := c.models.ref()
	if err != nil {
		return nil, err
	}
	dir, err := filepath.Abs(c.dir)
	if err != nil {
		return nil, err
	}
	if st, err := os.Stat(dir); err != nil {
		return nil, err
	} else if !st.IsDir() {
		return nil, fmt.Errorf("-dir %s isn't a directory", dir)
	}
	st, err := openStore(c.db)
	if err != nil {
		return nil, err
	}
	m := newModels(&c.models)
	s, err := newSessions(m, st, ref, dir)
	if err != nil {
		st.close()
		return nil, err
	}
	s.cleanup = func() {
		m.close()
		st.close()
	}
	return s, nil
}

// Sessions are all the conversations, those of this run and those saved by
// earlier ones, for a user interface.
type Sessions struct {
	models       modelSource
	store        *store
	defaultModel ModelRef
	dir          string // of new conversations
	// cleanup releases what open made, after everything has stopped.
	cleanup func()

	// ctx ends the replies being generated, by pumps.
	ctx    context.Context
	cancel context.CancelFunc
	pumps  sync.WaitGroup

	// mu guards the fields below.  A Conversation's lock may not be held
	// when locking it.
	mu sync.Mutex
	// saved are the saved conversations that haven't been opened, and
	// opened those that have, and new ones, by ID.
	saved  map[string]storedConversation
	opened map[string]*Conversation

	// changedMu guards changed, which is closed when what List returns
	// changes.
	changedMu sync.Mutex
	changed   chan struct{}
}

func newSessions(models modelSource, st *store, defaultModel ModelRef, dir string) (*Sessions, error) {
	list, err := st.list()
	if err != nil {
		return nil, fmt.Errorf("while reading the saved conversations: %w", err)
	}
	s := &Sessions{
		models:       models,
		store:        st,
		defaultModel: defaultModel,
		dir:          dir,
		cleanup:      func() {},
		saved:        map[string]storedConversation{},
		opened:       map[string]*Conversation{},
		changed:      make(chan struct{}),
	}
	s.ctx, s.cancel = context.WithCancel(context.Background())
	for _, c := range list {
		s.saved[c.ID] = c
	}
	return s, nil
}

// Close stops the replies being generated, and releases everything.
func (s *Sessions) Close() {
	s.cancel()
	s.pumps.Wait()
	s.cleanup()
}

// Changed returns a channel that's closed when what List returns changes.
func (s *Sessions) Changed() <-chan struct{} {
	s.changedMu.Lock()
	defer s.changedMu.Unlock()
	return s.changed
}

func (s *Sessions) notify() {
	s.changedMu.Lock()
	defer s.changedMu.Unlock()
	close(s.changed)
	s.changed = make(chan struct{})
}

// Summary is a conversation in a list of them.
type Summary struct {
	ID string
	// Title is the start of its first message, or "" if there's none.
	Title   string
	Model   ModelRef
	Updated time.Time
	// Pumping is whether a reply is being generated.
	Pumping bool
	// NeedsApproval is whether it's waiting for the user to approve
	// something.
	NeedsApproval bool
	// Parent and Purpose are a sub-conversation's: see subSpec.
	Parent, Purpose string
}

// List returns the user's conversations, the last one used first.
func (s *Sessions) List() []Summary {
	list := slices.DeleteFunc(s.all(), func(s Summary) bool { return s.Parent != "" })
	slices.SortFunc(list, func(a, b Summary) int {
		return cmp.Or(b.Updated.Compare(a.Updated), strings.Compare(a.ID, b.ID))
	})
	return list
}

// all returns every conversation, and sub-conversation, in no order.
func (s *Sessions) all() []Summary {
	s.mu.Lock()
	var out []Summary
	for _, c := range s.saved {
		out = append(out, Summary{ID: c.ID, Title: c.Title, Model: c.Model, Updated: c.Updated, Parent: c.Parent, Purpose: c.Purpose})
	}
	var opened []*Conversation
	for _, c := range s.opened {
		opened = append(opened, c)
	}
	s.mu.Unlock()
	for _, c := range opened {
		out = append(out, c.summary())
	}
	return out
}

// New returns a new conversation with the default model and system prompt.  If
// there's one already that nothing has been done with, it returns that.  It's
// saved once it has a message.
func (s *Sessions) New() *Conversation {
	s.mu.Lock()
	var opened []*Conversation
	for _, c := range s.opened {
		opened = append(opened, c)
	}
	s.mu.Unlock()
	for _, c := range opened {
		if c.parent == "" && c.untouched() {
			return c
		}
	}
	now := time.Now()
	c := newConversation(s.models, storedConversation{
		ID:      uuid.New().String(),
		Model:   s.defaultModel,
		Dir:     s.dir,
		Created: now,
		Updated: now,
	}, nil)
	c.system = newSystemPrompt(c.env(false))
	c.initialModel, c.initialSystem = c.model, c.system
	s.add(c)
	s.notify()
	return c
}

// attach gives c what it needs of s.
func (s *Sessions) attach(c *Conversation) {
	c.store = s.store
	c.onSummary = s.notify
	c.review = s.reviewAction
}

// add starts keeping c.
func (s *Sessions) add(c *Conversation) {
	s.attach(c)
	s.mu.Lock()
	defer s.mu.Unlock()
	s.opened[c.id] = c
	delete(s.saved, c.id)
}

// errNoConversation is returned for an ID that isn't a conversation's.
var errNoConversation = errors.New("there's no such conversation")

// errReadOnly is returned for changes to a sub-conversation by the user.
var errReadOnly = errors.New("sub-conversations can only be read")

// Get returns a conversation by its ID.
func (s *Sessions) Get(id string) (*Conversation, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if c, ok := s.opened[id]; ok {
		return c, nil
	}
	meta, ok := s.saved[id]
	if !ok {
		return nil, errNoConversation
	}
	msgs, approvals, err := s.store.messages(id)
	if err != nil {
		return nil, err
	}
	c := newConversation(s.models, meta, msgs)
	c.approvals = approvals
	s.attach(c)
	s.opened[id] = c
	delete(s.saved, id)
	return c, nil
}

// Send adds a message from the user to c, and generates replies until the user
// has to say something again, without waiting for them.  Errors with the
// replies are in c's Snapshots.
func (s *Sessions) Send(c *Conversation, text string, images ...llm.Image) error {
	if s.ctx.Err() != nil {
		return errors.New("shutting down")
	}
	if c.parent != "" {
		return errReadOnly
	}
	if len(images) > 0 {
		if can, known := s.models.vision(c.Snapshot().Model); known && !can {
			return errors.New("the model can't see images")
		}
	}
	if err := c.makeScratchDir(); err != nil {
		return err
	}
	c.AddUserMessage(text, images...)
	// If a reply is being generated, its Pump submits the message, and this
	// one returns at once.
	s.pumps.Go(func() {
		if c.Pump(s.ctx) != nil {
			return
		}
		if err := s.suggestTitle(c); err != nil && !errors.Is(err, context.Canceled) {
			log.Printf("while getting a title for conversation %s: %v", c.id, err)
		}
	})
	return nil
}

// SetModel changes the model that c's next replies are from, if there is one
// called that.
func (s *Sessions) SetModel(ctx context.Context, c *Conversation, ref ModelRef) error {
	if c.parent != "" {
		return errReadOnly
	}
	ref = ref.canonical()
	if err := s.models.check(ctx, ref); err != nil {
		return err
	}
	return c.setModel(ref)
}
