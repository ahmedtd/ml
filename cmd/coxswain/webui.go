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
	"sync"
	"syscall"
	"time"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/google/subcommands"
)

// The web user interface is static files, which use React without a build
// step: the browser runs static/app.js as it is.  The server holds the
// conversation, which every page that's open shows, and can add to.

//go:embed static
var staticFS embed.FS

// WebUICommand serves the agent loop to a browser.
type WebUICommand struct {
	backend   backendFlags
	listen    string
	staticDir string
}

var _ subcommands.Command = (*WebUICommand)(nil)

func (*WebUICommand) Name() string { return "webui" }

func (*WebUICommand) Synopsis() string { return "Run the agent loop in a web browser" }

func (*WebUICommand) Usage() string { return `` }

func (c *WebUICommand) SetFlags(f *flag.FlagSet) {
	c.backend.SetFlags(f)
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
	// Listen first, to fail before loading the model if the port is taken.
	ln, err := net.Listen("tcp", c.listen)
	if err != nil {
		return err
	}
	defer ln.Close()

	b, err := c.backend.open(ctx)
	if err != nil {
		return err
	}
	defer b.close()

	files, err := fs.Sub(staticFS, "static")
	if err != nil {
		return err
	}
	if c.staticDir != "" {
		files = os.DirFS(c.staticDir)
	}

	ctx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()
	ui := newWebUI(ctx, NewConversation(b.chatter, b.opts, b.tools), b.model, b.vision, files)
	// The model mustn't be closed while it's generating.
	defer ui.wait()
	server := &http.Server{
		Handler:           ui,
		ReadHeaderTimeout: 10 * time.Second,
		// Ends the pages' event streams, which Shutdown waits for.
		BaseContext: func(net.Listener) context.Context { return ctx },
	}
	if addr, ok := ln.Addr().(*net.TCPAddr); ok && !addr.IP.IsLoopback() {
		log.Printf("warning: %v isn't only reachable from this machine, and there's no login", addr)
	}
	log.Printf("chat with %s at http://%s/", b.model, ln.Addr())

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
	// ctx ends replies being generated, and event streams.
	ctx     context.Context
	convo   *Conversation
	model   string
	vision  bool
	handler http.Handler

	// pumps are the running Pumps.
	pumps sync.WaitGroup

	mu sync.Mutex
	// images are the images in the conversation, by ID: see imageID.
	images map[string]llm.Image
}

func newWebUI(ctx context.Context, convo *Conversation, model string, vision bool, files fs.FS) *webUI {
	ui := &webUI{
		ctx:    ctx,
		convo:  convo,
		model:  model,
		vision: vision,
		images: map[string]llm.Image{},
	}
	mux := http.NewServeMux()
	mux.Handle("GET /", staticHandler(files))
	mux.HandleFunc("GET /api/events", ui.serveEvents)
	mux.HandleFunc("GET /api/images/{id}", ui.serveImage)
	mux.HandleFunc("POST /api/messages", ui.serveSend)
	mux.HandleFunc("POST /api/stop", ui.serveStop)
	// The model can make HTTP requests, so no other site that the browser
	// visits may talk to it.  CrossOriginProtection refuses requests that
	// they make to this one, and checkHost those that they make to themselves
	// after pointing their own name at this address (DNS rebinding).
	ui.handler = checkHost(http.NewCrossOriginProtection().Handler(mux))
	return ui
}

func (ui *webUI) ServeHTTP(w http.ResponseWriter, r *http.Request) { ui.handler.ServeHTTP(w, r) }

// wait waits for the replies being generated to end, once ctx is done.
func (ui *webUI) wait() { ui.pumps.Wait() }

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

// webEvent is a change to the conversation, as a page sees it.
type webEvent struct {
	Model  string `json:"model"`
	Vision bool   `json:"vision"`

	// Messages replace the page's from index Start on.
	Start    int          `json:"start"`
	Messages []webMessage `json:"messages"`
	// Queued are to be submitted after the reply being generated.
	Queued []webMessage `json:"queued"`

	Generating bool `json:"generating"`
	// Stopped is whether the last reply was stopped by the user, and Error
	// what else went wrong with it.
	Stopped bool   `json:"stopped"`
	Error   string `json:"error"`
}

type webMessage struct {
	Role      string        `json:"role"`
	Thinking  string        `json:"thinking"`
	Content   string        `json:"content"`
	Images    []string      `json:"images"` // IDs
	ToolCalls []webToolCall `json:"toolCalls"`
	// ToolName is the tool that a tool's message is the result of.
	ToolName string `json:"toolName"`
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

// serveEvents streams webEvents, as server-sent events: one with the whole
// conversation, and then one for each change.
func (ui *webUI) serveEvents(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-store")
	rc := http.NewResponseController(w)
	start := 0
	for {
		s := ui.convo.Snapshot()
		ev := webEvent{
			Model:      ui.model,
			Vision:     ui.vision,
			Start:      start,
			Messages:   toWebMessages(s.Messages[start:]),
			Queued:     toWebMessages(s.Queued),
			Generating: s.Pumping,
		}
		if errors.Is(s.Err, context.Canceled) {
			ev.Stopped = true
		} else if s.Err != nil {
			ev.Error = s.Err.Error()
		}
		start = s.Settled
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
		for _, wait := range []<-chan struct{}{after(eventInterval), s.Changed} {
			select {
			case <-wait:
			case <-r.Context().Done():
				return
			case <-ui.ctx.Done():
				return
			}
		}
	}
}

// after is time.After, as a channel that's closed.
func after(d time.Duration) <-chan struct{} {
	c := make(chan struct{})
	time.AfterFunc(d, func() { close(c) })
	return c
}

// maxSendBytes bounds the size of a message with its images.
const maxSendBytes = 64 << 20

// sendRequest is the body of a request to send a message.
type sendRequest struct {
	Text string `json:"text"`
	// Images are image files, in base64.
	Images [][]byte `json:"images"`
}

func (ui *webUI) serveSend(w http.ResponseWriter, r *http.Request) {
	var req sendRequest
	if err := json.UnmarshalRead(http.MaxBytesReader(w, r.Body, maxSendBytes), &req); err != nil {
		if tooBig := (*http.MaxBytesError)(nil); errors.As(err, &tooBig) {
			http.Error(w, fmt.Sprintf("the message is more than %d MiB", maxSendBytes>>20), http.StatusRequestEntityTooLarge)
			return
		}
		http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
		return
	}
	if strings.TrimSpace(req.Text) == "" {
		http.Error(w, "the message is empty", http.StatusBadRequest)
		return
	}
	if len(req.Images) > 0 && !ui.vision {
		http.Error(w, "the model can't see images", http.StatusBadRequest)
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
	if ui.ctx.Err() != nil {
		http.Error(w, "shutting down", http.StatusServiceUnavailable)
		return
	}

	ui.mu.Lock()
	for _, img := range images {
		ui.images[imageID(img)] = img
	}
	ui.mu.Unlock()
	ui.convo.AddUserMessage(req.Text, images...)
	// If a reply is being generated, its Pump submits the message, and this
	// one returns at once.  Pages get errors from the conversation.
	ui.pumps.Go(func() {
		if err := ui.convo.Pump(ui.ctx); err != nil && !errors.Is(err, context.Canceled) {
			log.Printf("Error: %v", err)
		}
	})
	w.WriteHeader(http.StatusNoContent)
}

func (ui *webUI) serveStop(w http.ResponseWriter, r *http.Request) {
	ui.convo.Cancel()
	w.WriteHeader(http.StatusNoContent)
}

// imageID names an image by its contents.
func imageID(img llm.Image) string {
	sum := sha256.Sum256(img)
	return hex.EncodeToString(sum[:])
}

func (ui *webUI) serveImage(w http.ResponseWriter, r *http.Request) {
	ui.mu.Lock()
	img, ok := ui.images[r.PathValue("id")]
	ui.mu.Unlock()
	if !ok {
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
