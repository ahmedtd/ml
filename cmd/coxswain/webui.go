package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json/v2"
	"errors"
	"flag"
	"fmt"
	"image"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/netip"
	"os"
	"os/signal"
	"path"
	"strings"
	"syscall"
	"time"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/google/subcommands"
)

// The web user interface is static files, which use React without a build
// step: the browser runs static/app.js as it is.  The server holds the
// conversations.  Each page shows one, named by its URL's fragment, and a list
// of them all, and several pages can show the same one.

//go:embed static
var staticFS embed.FS

// WebUICommand serves the agent loop to a browser.
type WebUICommand struct {
	sessions  sessionFlags
	listen    string
	staticDir string
}

var _ subcommands.Command = (*WebUICommand)(nil)

func (*WebUICommand) Name() string { return "webui" }

func (*WebUICommand) Synopsis() string { return "Run the agent loop in a web browser" }

func (*WebUICommand) Usage() string { return `` }

func (c *WebUICommand) SetFlags(f *flag.FlagSet) {
	c.sessions.SetFlags(f)
	f.StringVar(&c.listen, "listen", "127.0.0.1:8080", "the address to serve on; there's no login, so anyone who can reach it can use the model and its tools")
	f.StringVar(&c.staticDir, "static-dir", "", "serve the page's files from this directory, rather than the copies in the binary, to try changes to them by reloading")
}

func (c *WebUICommand) Execute(ctx context.Context, f *flag.FlagSet, _ ...any) subcommands.ExitStatus {
	if err := c.do(ctx); err != nil {
		log.Printf("Error: %v", err)
		return subcommands.ExitFailure
	}
	return subcommands.ExitSuccess
}

func (c *WebUICommand) do(ctx context.Context) error {
	ln, err := net.Listen("tcp", c.listen)
	if err != nil {
		return err
	}
	defer ln.Close()

	sessions, err := c.sessions.open()
	if err != nil {
		return err
	}
	defer sessions.Close()

	files, err := fs.Sub(staticFS, "static")
	if err != nil {
		return err
	}
	if c.staticDir != "" {
		files = os.DirFS(c.staticDir)
	}

	ctx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()
	server := &http.Server{
		Handler:           newWebUI(ctx, sessions, files),
		ReadHeaderTimeout: 10 * time.Second,
		// Ends the pages' event streams, which Shutdown waits for.
		BaseContext: func(net.Listener) context.Context { return ctx },
	}
	if addr, ok := ln.Addr().(*net.TCPAddr); ok && !addr.IP.IsLoopback() {
		log.Printf("warning: %v isn't only reachable from this machine, and there's no login", addr)
	}
	log.Printf("serving http://%s/", ln.Addr())

	serveErr := make(chan error, 1)
	go func() { serveErr <- server.Serve(ln) }()
	select {
	case err := <-serveErr:
		stop()
		return err
	case <-ctx.Done():
	}
	// Another interrupt kills the process.
	stop()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	return server.Shutdown(shutdownCtx)
}

// webUI is the web user interface's HTTP handler.
type webUI struct {
	// ctx ends event streams.
	ctx      context.Context
	sessions *Sessions
	handler  http.Handler
}

func newWebUI(ctx context.Context, sessions *Sessions, files fs.FS) *webUI {
	ui := &webUI{ctx: ctx, sessions: sessions}
	mux := http.NewServeMux()
	mux.Handle("GET /", staticHandler(files))
	mux.HandleFunc("GET /api/models", ui.serveModels)
	mux.HandleFunc("POST /api/conversations", ui.serveNew)
	conversation := func(pattern string, f func(http.ResponseWriter, *http.Request, *Conversation)) {
		method, path, _ := strings.Cut(pattern, " ")
		mux.HandleFunc(method+" /api/conversations/{id}"+path, func(w http.ResponseWriter, r *http.Request) {
			if c, ok := ui.conversation(w, r.PathValue("id")); ok {
				f(w, r, c)
			}
		})
	}
	conversation("GET /events", ui.serveEvents)
	conversation("GET /images/{image}", ui.serveImage)
	conversation("POST /messages", ui.serveSend)
	conversation("POST /stop", ui.serveStop)
	conversation("POST /decision", ui.serveDecide)
	conversation("POST /compact", ui.serveCompact)
	conversation("PUT /system", ui.serveSetSystem)
	conversation("PUT /model", ui.serveSetModel)
	// The model can make HTTP requests, so no other site that the browser
	// visits may talk to it.  CrossOriginProtection refuses requests that
	// they make to this one, and checkHost those that they make to themselves
	// after pointing their own name at this address (DNS rebinding).
	ui.handler = checkHost(http.NewCrossOriginProtection().Handler(mux))
	return ui
}

func (ui *webUI) ServeHTTP(w http.ResponseWriter, r *http.Request) { ui.handler.ServeHTTP(w, r) }

// conversation returns a conversation by its ID, or replies with an error.
func (ui *webUI) conversation(w http.ResponseWriter, id string) (*Conversation, bool) {
	c, err := ui.sessions.Get(id)
	if errors.Is(err, errNoConversation) {
		http.Error(w, err.Error(), http.StatusNotFound)
		return nil, false
	}
	if err != nil {
		log.Printf("while opening conversation %s: %v", id, err)
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return nil, false
	}
	return c, true
}

// readJSON reads a request's body into v, or replies with an error.
func readJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	err := json.UnmarshalRead(http.MaxBytesReader(w, r.Body, maxBodyBytes), v)
	if tooBig := (*http.MaxBytesError)(nil); errors.As(err, &tooBig) {
		http.Error(w, fmt.Sprintf("that's more than %d MiB", maxBodyBytes>>20), http.StatusRequestEntityTooLarge)
		return false
	}
	if err != nil {
		http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
		return false
	}
	return true
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	if err := json.MarshalWrite(w, v); err != nil {
		log.Printf("while writing a response: %v", err)
	}
}

// checkHost refuses requests to a host given by a name other than localhost.
func checkHost(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host := r.Host
		if name, _, err := net.SplitHostPort(host); err == nil {
			host = name
		}
		host = strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
		if _, err := netip.ParseAddr(host); err != nil && !strings.EqualFold(host, "localhost") {
			http.Error(w, "open this page by its IP address, or as localhost", http.StatusForbidden)
			return
		}
		h.ServeHTTP(w, r)
	})
}

// contentTypes are the types of the kinds of static files there are.
// (mime.TypeByExtension's answers depend on the machine.)
var contentTypes = map[string]string{
	".css":  "text/css; charset=utf-8",
	".html": "text/html; charset=utf-8",
	".js":   "text/javascript; charset=utf-8",
	".svg":  "image/svg+xml",
}

func staticHandler(files fs.FS) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/")
		if name == "" {
			name = "index.html"
		}
		contentType, ok := contentTypes[path.Ext(name)]
		if !ok || !fs.ValidPath(name) {
			http.NotFound(w, r)
			return
		}
		content, err := fs.ReadFile(files, name)
		if errors.Is(err, fs.ErrNotExist) {
			http.NotFound(w, r)
			return
		}
		if err != nil {
			log.Printf("while reading static file %s: %v", name, err)
			http.Error(w, "internal error", http.StatusInternalServerError)
			return
		}
		h := w.Header()
		// Have the browser check every file, so that it doesn't mix those of
		// different builds.
		h.Set("Cache-Control", "no-cache")
		h.Set("ETag", fmt.Sprintf(`"%x"`, sha256.Sum256(content)))
		h.Set("Content-Type", contentType)
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
		http.ServeContent(w, r, name, time.Time{}, bytes.NewReader(content))
	})
}

// webEvent is a change, as a page sees it: to its conversation, or to the list
// of them, or both.
type webEvent struct {
	Conversation *webConversation `json:"conversation,omitzero"`
	List         []webSummary     `json:"list,omitzero"`
	// Subs are the conversation's sub-conversations.  They come with List.
	Subs []webSummary `json:"subs,omitzero"`
}

type webSummary struct {
	ID         string    `json:"id"`
	Title      string    `json:"title"`
	Model      string    `json:"model"`
	Updated    time.Time `json:"updated"`
	Generating bool      `json:"generating"`
	// NeedsApproval is whether it's waiting for the user's approval.
	NeedsApproval bool   `json:"needsApproval"`
	Purpose       string `json:"purpose,omitzero"` // of a sub-conversation
}

type webConversation struct {
	ID string `json:"id"`
	// Parent and Purpose are a sub-conversation's.
	Parent  string   `json:"parent"`
	Purpose string   `json:"purpose"`
	Model   ModelRef `json:"model"`
	// BlindModel is whether the model is known not to see images.
	BlindModel bool   `json:"blindModel"`
	ScratchDir string `json:"scratchDir"`
	System     string `json:"system"`
	// Tools are those that the model is given, along with System, and
	// ToolsKnown is whether it's known that it can call them.
	Tools      []webTool `json:"tools"`
	ToolsKnown bool      `json:"toolsKnown"`
	// Started is whether it's too late to edit System.
	Started bool `json:"started"`

	// Messages replace the page's from index Start on.
	Start    int          `json:"start"`
	Messages []webMessage `json:"messages"`
	// Pending is the action that's waiting for approval, if there is one.
	Pending *Approval `json:"pending"`
	// Queued are to be submitted after the reply being generated.
	Queued []webMessage `json:"queued"`

	Context ContextState `json:"context"`
	// Compactions are those so far, Compacting whether one is being made, and
	// CompactError why the last one couldn't be.
	Compactions  []Compaction `json:"compactions"`
	Compacting   bool         `json:"compacting"`
	CompactError string       `json:"compactError"`

	Generating bool `json:"generating"`
	// Loading is whether the reply is waiting for its model.
	Loading bool `json:"loading"`
	// Stopped is whether the last reply was stopped by the user, and Error
	// what else went wrong with it.
	Stopped bool   `json:"stopped"`
	Error   string `json:"error"`
	// SaveError is why the conversation couldn't be saved, if it couldn't.
	SaveError string `json:"saveError"`
}

type webTool struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Parameters  string `json:"parameters"` // a JSON Schema, indented
}

type webMessage struct {
	Role      string        `json:"role"`
	Thinking  string        `json:"thinking"`
	Content   string        `json:"content"`
	Images    []string      `json:"images"` // IDs
	ToolCalls []webToolCall `json:"toolCalls"`
	// ToolName is the tool that a tool's message is the result of.
	ToolName string `json:"toolName"`
	// Approval is that of the call it's the result of, if it needed one.
	Approval *Approval `json:"approval,omitempty"`
}

type webToolCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func toWebMessages(msgs []llm.Message) []webMessage {
	var out []webMessage
	for _, m := range msgs {
		wm := webMessage{
			Role:     string(m.Role),
			Thinking: m.Thinking,
			Content:  m.Content,
			ToolName: m.ToolName,
		}
		for _, img := range m.Images {
			wm.Images = append(wm.Images, imageID(img))
		}
		for _, tc := range m.ToolCalls {
			wm.ToolCalls = append(wm.ToolCalls, webToolCall{Name: tc.Name, Arguments: string(tc.Arguments)})
		}
		out = append(out, wm)
	}
	return out
}

// eventInterval is the least time between a page's events, so that a fast
// reply's tokens are sent several at a time.
const eventInterval = 40 * time.Millisecond

// webConversation returns c's state, with its messages from index start on.
func (ui *webUI) webConversation(c *Conversation, s Snapshot, start int) *webConversation {
	can, known := ui.sessions.models.vision(s.Model)
	tools, toolsKnown := ui.sessions.models.toolsFor(s.Model)
	if c.parent != "" {
		// They may have others: see subSpec.configure.
		tools, toolsKnown = nil, false
	}
	wc := &webConversation{
		ToolsKnown: toolsKnown,
		ID:         c.id,
		Parent:     c.parent,
		Purpose:    c.purpose,
		Model:      s.Model,
		BlindModel: known && !can,
		ScratchDir: c.ScratchDir(),
		Pending:    s.Pending,
		System:     s.System,
		Started:    s.Started,
		Start:      start,
		Messages:   toWebMessages(s.Messages[start:]),
		Queued:     toWebMessages(s.Queued),
		Generating: s.Pumping,
		Loading:    s.Loading,

		Context:     s.Context,
		Compactions: s.Compactions,
		Compacting:  s.Compacting,
	}
	if s.CompactErr != nil {
		wc.CompactError = s.CompactErr.Error()
	}
	for i := range wc.Messages {
		wc.Messages[i].Approval = s.Approvals[start+i]
	}
	specs, err := toolSpecs(tools)
	if err != nil {
		// Replies fail with the same error.
		log.Printf("while describing the tools: %v", err)
	}
	for _, t := range specs {
		wc.Tools = append(wc.Tools, webTool{t.Name, strings.TrimSpace(t.Description), indentJSON(t.Parameters)})
	}
	if errors.Is(s.Err, context.Canceled) {
		wc.Stopped = true
	} else if s.Err != nil {
		wc.Error = s.Err.Error()
	}
	if s.SaveErr != nil {
		wc.SaveError = s.SaveErr.Error()
	}
	return wc
}

func toWebSummaries(sums []Summary) []webSummary {
	list := []webSummary{}
	for _, s := range sums {
		list = append(list, webSummary{ID: s.ID, Title: s.Title, Model: s.Model.Model, Updated: s.Updated, Generating: s.Pumping, NeedsApproval: s.NeedsApproval, Purpose: s.Purpose})
	}
	return list
}

// serveEvents streams webEvents, as server-sent events: one with the whole
// conversation and the list, and then one for each change.
func (ui *webUI) serveEvents(w http.ResponseWriter, r *http.Request, c *Conversation) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-store")
	rc := http.NewResponseController(w)
	start := 0
	var changed, listChanged <-chan struct{}
	isNew := func(ch <-chan struct{}) bool {
		if ch == nil {
			return true
		}
		select {
		case <-ch:
			return true
		default:
			return false
		}
	}
	for {
		var ev webEvent
		if isNew(changed) {
			s := c.Snapshot()
			ev.Conversation = ui.webConversation(c, s, start)
			start, changed = s.Settled, s.Changed
		}
		if isNew(listChanged) {
			// Before the list, so as not to miss changes after it.
			listChanged = ui.sessions.Changed()
			ev.List = toWebSummaries(ui.sessions.List())
			ev.Subs = toWebSummaries(ui.sessions.Subs(c.id))
		}
		data, err := json.Marshal(&ev)
		if err != nil {
			log.Printf("while marshaling an event: %v", err)
			return
		}
		// JSON has no newlines, which would end the data.
		if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
			return
		}
		if err := rc.Flush(); err != nil {
			return
		}
		select {
		case <-time.After(eventInterval):
		case <-r.Context().Done():
			return
		case <-ui.ctx.Done():
			return
		}
		select {
		case <-changed:
		case <-listChanged:
		case <-r.Context().Done():
			return
		case <-ui.ctx.Done():
			return
		}
	}
}

func (ui *webUI) serveModels(w http.ResponseWriter, r *http.Request) {
	refs := ui.sessions.models.available(r.Context())
	if refs == nil {
		refs = []ModelRef{}
	}
	writeJSON(w, refs)
}

func (ui *webUI) serveNew(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, map[string]string{"id": ui.sessions.New().id})
}

// maxBodyBytes bounds the size of a request, such as a message with its images.
const maxBodyBytes = 64 << 20

// sendRequest is the body of a request to send a message.
type sendRequest struct {
	Text string `json:"text"`
	// Images are image files, in base64.
	Images [][]byte `json:"images"`
}

func (ui *webUI) serveSend(w http.ResponseWriter, r *http.Request, c *Conversation) {
	var req sendRequest
	if !readJSON(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.Text) == "" {
		http.Error(w, "the message is empty", http.StatusBadRequest)
		return
	}
	var images []llm.Image
	for _, data := range req.Images {
		if _, _, err := image.DecodeConfig(bytes.NewReader(data)); err != nil {
			http.Error(w, fmt.Sprintf("can't read an image: %v (PNG, JPEG and GIF work)", err), http.StatusBadRequest)
			return
		}
		images = append(images, data)
	}
	// Pages get the replies' errors from the conversation.
	if err := ui.sessions.Send(c, req.Text, images...); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (ui *webUI) serveCompact(w http.ResponseWriter, r *http.Request, c *Conversation) {
	var req struct {
		Focus string `json:"focus"`
	}
	if !readJSON(w, r, &req) {
		return
	}
	if err := ui.sessions.Compact(c, req.Focus); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (ui *webUI) serveStop(w http.ResponseWriter, r *http.Request, c *Conversation) {
	c.Cancel()
	w.WriteHeader(http.StatusNoContent)
}

func (ui *webUI) serveDecide(w http.ResponseWriter, r *http.Request, c *Conversation) {
	var req struct {
		ID    string `json:"id"` // of the Approval
		Allow bool   `json:"allow"`
	}
	if !readJSON(w, r, &req) {
		return
	}
	if err := c.Decide(req.ID, req.Allow); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (ui *webUI) serveSetSystem(w http.ResponseWriter, r *http.Request, c *Conversation) {
	var req struct {
		Text string `json:"text"`
	}
	if !readJSON(w, r, &req) {
		return
	}
	if err := c.SetSystem(req.Text); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (ui *webUI) serveSetModel(w http.ResponseWriter, r *http.Request, c *Conversation) {
	var ref ModelRef
	if !readJSON(w, r, &ref) {
		return
	}
	ref.Model = strings.TrimSpace(ref.Model)
	if err := ui.sessions.SetModel(r.Context(), c, ref); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// imageID names an image by its contents.
func imageID(img llm.Image) string {
	sum := sha256.Sum256(img)
	return hex.EncodeToString(sum[:])
}

func (ui *webUI) serveImage(w http.ResponseWriter, r *http.Request, c *Conversation) {
	img := findImage(c.Snapshot(), r.PathValue("image"))
	if img == nil {
		http.NotFound(w, r)
		return
	}
	_, kind, err := image.DecodeConfig(bytes.NewReader(img))
	if err != nil {
		http.Error(w, "internal error", http.StatusInternalServerError)
		return
	}
	// The kinds are "png", "jpeg" and "gif".
	w.Header().Set("Content-Type", "image/"+kind)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "private, max-age=31536000, immutable")
	w.Write(img)
}

// findImage returns the image in a conversation with this ID, or nil.
func findImage(s Snapshot, id string) llm.Image {
	for _, msgs := range [][]llm.Message{s.Messages, s.Queued} {
		for _, m := range msgs {
			for _, img := range m.Images {
				if imageID(img) == id {
					return img
				}
			}
		}
	}
	return nil
}
