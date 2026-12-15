// Command ollamafetch fetches a model from an Ollama registry into Ollama's
// local store, as "ollama pull" does, without an Ollama server.
//
//	go run ./cmd/ollamafetch gemma4:12b
//
// The model lands in $OLLAMA_MODELS, or ~/.ollama/models if that's unset (or
// in -models), where Ollama, and this repo's ollama: models, find it.
//
// As "ollama pull" does, it fetches the model's manifest; if that's a
// manifest list, it picks the variant for -runner (by default, llama.cpp's
// GGUF variant, falling back to ggml's and then MLX's).  It downloads the
// layers that aren't already in the store, checks their SHA-256 digests,
// writes the manifest (in both of Ollama's manifest trees, so that older
// Ollamas find it too), and removes blobs that only an older version of the
// model used, unless $OLLAMA_NOPRUNE is set.
//
// Unlike "ollama pull", it doesn't check the model's minimum Ollama version,
// or that the MLX runtime is present for a model that needs it.  It
// downloads each blob over one connection, as Ollama does for MLX models,
// rather than in parts.
package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/transfer"
	"github.com/ollama/ollama/types/model"
)

var (
	models   = flag.String("models", "", "Ollama's model store (default: $OLLAMA_MODELS, or ~/.ollama/models)")
	runner   = flag.String("runner", "", "from a manifest list, the variant for this runner: llamacpp, ggml or mlx (default: llamacpp, else ggml, else mlx)")
	insecure = flag.Bool("insecure", false, "allow registries over plain HTTP, and redirects to any host")
)

const userAgent = "ollamafetch"

func main() {
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: %s [flags] model...\n", os.Args[0])
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() == 0 {
		flag.Usage()
		os.Exit(2)
	}
	if *models != "" {
		// envconfig, and so the manifest package, reads it.
		os.Setenv("OLLAMA_MODELS", *models)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	for _, name := range flag.Args() {
		p := newPrinter(os.Stderr)
		if err := pull(ctx, name, options{Runner: *runner, Insecure: *insecure}, p.status, p.progress); err != nil {
			p.finish()
			log.Fatalf("%s: %v", name, err)
		}
		p.finish()
	}
}

type options struct {
	Runner   string
	Insecure bool
}

// pull fetches the named model into the store, reporting each step to
// status and the download's bytes to progress.
func pull(ctx context.Context, name string, opts options, status func(string), progress func(completed, total int64)) error {
	n := model.ParseName(name)
	if !n.IsFullyQualified() {
		return fmt.Errorf("invalid model name")
	}
	if n.ProtocolScheme == "http" && !opts.Insecure {
		return errors.New("insecure protocol http (use -insecure)")
	}
	r := &registry{name: n, insecure: opts.Insecure}

	// The blobs the model's current version uses, which are removed at the
	// end if the new one doesn't use them.
	unused := make(map[string]bool)
	if digests, err := manifest.ReferencedBlobDigestsForName(n); err == nil {
		for _, d := range digests {
			if path, err := manifest.BlobsPath(d); err == nil {
				if _, err := os.Stat(path); err == nil {
					unused[d] = true
				}
			}
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		log.Printf("the model's existing manifest is unreadable: %v", err)
	}

	status("pulling manifest")
	mf, data, err := r.manifest(ctx)
	if err != nil {
		return fmt.Errorf("pull model manifest: %w", err)
	}
	var childDigest string
	if mf.MediaType == manifest.MediaTypeManifestList {
		if mf, childDigest, err = r.selectManifest(ctx, mf, opts.Runner); err != nil {
			return err
		}
	} else if opts.Runner != "" && mf.Runner != "" && !strings.EqualFold(mf.Runner, opts.Runner) {
		return fmt.Errorf("%w for runners: %s", manifest.ErrNoCompatibleManifest, opts.Runner)
	}

	layers := mf.Layers
	if mf.Config.Digest != "" {
		layers = append(layers, mf.Config)
	}
	// The transfer package checks each blob's digest as it's downloaded.
	if err := r.download(ctx, layers, progress); err != nil {
		return err
	}

	status("writing manifest")
	if err := manifest.WriteManifestData(n, data); err != nil {
		return err
	}
	// A legacy manifest (in manifests/ rather than manifests-v2/), for older
	// Ollamas and this repo's models/ollama, which also lists the manifests'
	// own blobs so that an older Ollama doesn't remove them.
	anchors := []string{fmt.Sprintf("sha256:%x", sha256.Sum256(data))}
	if childDigest != "" {
		anchors = append(anchors, childDigest)
	}
	if err := manifest.WriteLegacyAnchor(n, mf, anchors...); err != nil {
		log.Printf("couldn't write the legacy manifest: %v", err)
	}

	for _, l := range layers {
		delete(unused, l.Digest)
	}
	if !envconfig.NoPrune() && len(unused) > 0 {
		status("removing unused layers")
		var candidates []string
		for d := range unused {
			candidates = append(candidates, d)
		}
		if _, err := manifest.RemoveUnreferencedBlobs(candidates...); err != nil {
			status(fmt.Sprintf("couldn't remove unused layers: %v", err))
		}
	}
	status("success")
	return nil
}

// registry talks to the registry that serves a model, as Ollama's server
// does.
type registry struct {
	name     model.Name
	insecure bool

	mu    sync.Mutex
	token string
}

func (r *registry) baseURL() *url.URL {
	u := r.name.BaseURL()
	if r.insecure {
		u.Scheme = "http"
	}
	return u
}

// manifest fetches the model's manifest, which may be a manifest list.
func (r *registry) manifest(ctx context.Context) (*manifest.Manifest, []byte, error) {
	u := r.baseURL().JoinPath("v2", r.name.DisplayNamespaceModel(), "manifests", r.name.Tag)
	h := make(http.Header)
	h.Set("Accept", manifest.MediaTypeManifestList+", "+manifest.MediaTypeManifest)
	resp, err := r.do(ctx, http.MethodGet, u, h)
	if err != nil {
		return nil, nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, nil, err
	}
	var mf manifest.Manifest
	if err := json.Unmarshal(data, &mf); err != nil {
		return nil, nil, err
	}
	return &mf, data, nil
}

// selectManifest fetches the variant in a manifest list for runner, and
// returns it with its digest.
func (r *registry) selectManifest(ctx context.Context, list *manifest.Manifest, runner string) (*manifest.Manifest, string, error) {
	// Ollama's own default order depends on the platform (MLX first on
	// Apple Silicon), but this repo's models only read GGUF, so prefer it
	// everywhere.
	runners := []string{runner}
	if runner == "" {
		runners = []string{manifest.RunnerLlamaCPP, manifest.RunnerGGML, manifest.RunnerMLX}
	}
	var child *manifest.Manifest
	var err error
	for _, rn := range runners {
		if child, err = manifest.SelectManifestReferenceForRunner(list.Manifests, rn); !errors.Is(err, manifest.ErrNoCompatibleManifest) {
			break
		}
	}
	if err != nil {
		return nil, "", err
	}
	digest := child.BlobDigest()
	if digest == "" {
		return nil, "", errors.New("manifest list child is missing digest")
	}
	// The list doesn't give the child's size, which the download needs.
	u := r.baseURL().JoinPath("v2", r.name.DisplayNamespaceModel(), "blobs", digest)
	resp, err := r.do(ctx, http.MethodHead, u, nil)
	if err != nil {
		return nil, "", err
	}
	resp.Body.Close()
	size, err := strconv.ParseInt(resp.Header.Get("Content-Length"), 10, 64)
	if err != nil {
		return nil, "", fmt.Errorf("manifest %s: size: %w", digest, err)
	}
	layer := manifest.Layer{MediaType: manifest.MediaTypeManifest, Digest: digest, Size: size}
	if err := r.download(ctx, []manifest.Layer{layer}, nil); err != nil {
		return nil, "", err
	}

	path, err := manifest.BlobsPath(digest)
	if err != nil {
		return nil, "", err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	if got := fmt.Sprintf("sha256:%x", sha256.Sum256(data)); got != digest {
		os.Remove(path)
		return nil, "", fmt.Errorf("manifest %s: digest mismatch (got %s)", digest, got)
	}
	var mf manifest.Manifest
	if err := json.Unmarshal(data, &mf); err != nil {
		return nil, "", fmt.Errorf("manifest %s: %w", digest, err)
	}
	if mf.MediaType == manifest.MediaTypeManifestList {
		return nil, "", errors.New("nested manifest lists are not supported")
	}
	if mf.Runner == "" {
		mf.Runner = child.Runner
	}
	if mf.Format == "" {
		mf.Format = child.Format
	}
	return &mf, digest, nil
}

// download downloads the layers that aren't already in the store.
func (r *registry) download(ctx context.Context, layers []manifest.Layer, progress func(completed, total int64)) error {
	blobs := make([]transfer.Blob, len(layers))
	for i, l := range layers {
		blobs[i] = transfer.Blob{Digest: l.Digest, Size: l.Size}
	}
	dir, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}
	r.mu.Lock()
	token := r.token
	r.mu.Unlock()
	base := r.baseURL()
	return transfer.Download(ctx, transfer.DownloadOptions{
		Blobs:           blobs,
		BaseURL:         base.String(),
		DestDir:         dir,
		Repository:      r.name.DisplayNamespaceModel(),
		BodyConcurrency: max(1, int(envconfig.MaxTransferStreams())),
		Progress:        progress,
		Token:           token,
		GetToken: func(ctx context.Context, c transfer.AuthChallenge) (string, error) {
			return getToken(ctx, c, base.Host)
		},
		UserAgent:         userAgent,
		AllowPrivateHosts: r.insecure,
	})
}

// do makes a request of the registry, getting a token if it asks for one.
// A 404 is os.ErrNotExist.
func (r *registry) do(ctx context.Context, method string, u *url.URL, h http.Header) (*http.Response, error) {
	client := &http.Client{CheckRedirect: r.checkRedirect}
	for range 2 {
		req, err := http.NewRequestWithContext(ctx, method, u.String(), nil)
		if err != nil {
			return nil, err
		}
		if h != nil {
			req.Header = h.Clone()
		}
		req.Header.Set("User-Agent", userAgent)
		r.mu.Lock()
		if r.token != "" {
			req.Header.Set("Authorization", "Bearer "+r.token)
		}
		r.mu.Unlock()
		resp, err := client.Do(req)
		if err != nil {
			return nil, err
		}
		switch {
		case resp.StatusCode == http.StatusUnauthorized:
			resp.Body.Close()
			token, err := getToken(ctx, parseChallenge(resp.Header.Get("WWW-Authenticate")), u.Host)
			if err != nil {
				return nil, err
			}
			r.mu.Lock()
			r.token = token
			r.mu.Unlock()
		case resp.StatusCode == http.StatusNotFound:
			resp.Body.Close()
			return nil, os.ErrNotExist
		case resp.StatusCode >= http.StatusBadRequest:
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			resp.Body.Close()
			return nil, fmt.Errorf("%d: %s", resp.StatusCode, body)
		default:
			return resp, nil
		}
	}
	return nil, errors.New("unauthorized: access denied")
}

// allowedRedirectHosts are the hosts that may redirect to each other, as in
// Ollama's server.
var allowedRedirectHosts = []string{"ollama.com", "ollama.ai", "hf.co", "huggingface.co"}

func isAllowedHost(host string) bool {
	for _, h := range allowedRedirectHosts {
		if host == h || strings.HasSuffix(host, "."+h) {
			return true
		}
	}
	return false
}

// checkRedirect lets a registry redirect only to itself or, among the
// allowed hosts, to another, so that it can't point requests at internal
// addresses (unless -insecure).
func (r *registry) checkRedirect(req *http.Request, via []*http.Request) error {
	if len(via) > 10 {
		return errors.New("too many redirects")
	}
	if r.insecure || req.URL.Host == via[0].URL.Host {
		return nil
	}
	if isAllowedHost(via[0].URL.Hostname()) && isAllowedHost(req.URL.Hostname()) {
		return nil
	}
	return errors.New("blocked redirect to a different host")
}

// parseChallenge parses a WWW-Authenticate header, such as
// Bearer realm="https://ollama.com/token",service="ollama.com",scope="repository:library/gemma4:pull".
func parseChallenge(header string) transfer.AuthChallenge {
	header = strings.TrimPrefix(header, "Bearer ")
	value := func(key string) string {
		i := strings.Index(header, key+"=")
		if i < 0 {
			return ""
		}
		v := header[i+len(key)+1:]
		if rest, ok := strings.CutPrefix(v, `"`); ok {
			v, _, _ = strings.Cut(rest, `"`)
			return v
		}
		v, _, _ = strings.Cut(v, ",")
		return v
	}
	return transfer.AuthChallenge{Realm: value("realm"), Service: value("service"), Scope: value("scope")}
}

// getToken gets a token for the challenge from its realm, which must be on
// host.  As Ollama does, it signs the request with Ollama's key
// (~/.ollama/id_ed25519), which private models need; without the key, it
// asks anonymously, which is enough for public ones.
func getToken(ctx context.Context, c transfer.AuthChallenge, host string) (string, error) {
	u, err := url.Parse(c.Realm)
	if err != nil {
		return "", err
	}
	if u.Host != host {
		return "", fmt.Errorf("realm host %q does not match original host %q", u.Host, host)
	}
	q := u.Query()
	q.Add("service", c.Service)
	for _, s := range strings.Split(c.Scope, " ") {
		q.Add("scope", s)
	}
	q.Add("ts", strconv.FormatInt(time.Now().Unix(), 10))
	nonce, err := auth.NewNonce(rand.Reader, 16)
	if err != nil {
		return "", err
	}
	q.Add("nonce", nonce)
	u.RawQuery = q.Encode()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", userAgent)
	if hasKey() {
		empty := sha256.Sum256(nil)
		data := fmt.Sprintf("%s,%s,%s", http.MethodGet, u, base64.StdEncoding.EncodeToString([]byte(hex.EncodeToString(empty[:]))))
		signature, err := auth.Sign(ctx, []byte(data))
		if err != nil {
			return "", err
		}
		req.Header.Set("Authorization", signature)
	}
	client := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode >= http.StatusBadRequest {
		return "", fmt.Errorf("getting a token: %d: %s", resp.StatusCode, body)
	}
	var token struct {
		Token string `json:"token"`
	}
	if err := json.Unmarshal(body, &token); err != nil {
		return "", fmt.Errorf("getting a token: %w", err)
	}
	return token.Token, nil
}

func hasKey() bool {
	home, err := os.UserHomeDir()
	if err != nil {
		return false
	}
	_, err = os.Stat(filepath.Join(home, ".ollama", "id_ed25519"))
	return err == nil
}

// printer prints a pull's steps and progress, redrawing the progress line
// on a terminal.
type printer struct {
	w        *os.File
	terminal bool

	mu        sync.Mutex
	start     time.Time
	last      time.Time
	line      bool
	completed int64
	total     int64
}

func newPrinter(w *os.File) *printer {
	fi, err := w.Stat()
	return &printer{w: w, terminal: err == nil && fi.Mode()&os.ModeCharDevice != 0}
}

func (p *printer) status(s string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.endLine()
	fmt.Fprintln(p.w, s)
}

func (p *printer) progress(completed, total int64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	now := time.Now()
	if p.start.IsZero() {
		p.start = now
	}
	p.completed, p.total = completed, total
	every := 100 * time.Millisecond
	if !p.terminal {
		every = 10 * time.Second
	}
	if completed < total && now.Sub(p.last) < every {
		return
	}
	p.last = now
	p.draw()
}

func (p *printer) draw() {
	pct := 100.0
	if p.total > 0 {
		pct = 100 * float64(p.completed) / float64(p.total)
	}
	s := fmt.Sprintf("pulling model %5.1f%% %s/%s", pct, bytes(p.completed), bytes(p.total))
	if d := time.Since(p.start).Seconds(); d > 0.5 {
		s += fmt.Sprintf(" %s/s", bytes(int64(float64(p.completed)/d)))
	}
	if p.terminal {
		fmt.Fprintf(p.w, "\r\033[K%s", s)
		p.line = true
	} else {
		fmt.Fprintln(p.w, s)
	}
}

func (p *printer) endLine() {
	if p.line {
		fmt.Fprintln(p.w)
		p.line = false
	}
}

func (p *printer) finish() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.endLine()
}

func bytes(n int64) string {
	switch {
	case n >= 1e9:
		return fmt.Sprintf("%.2f GB", float64(n)/1e9)
	case n >= 1e6:
		return fmt.Sprintf("%.1f MB", float64(n)/1e6)
	case n >= 1e3:
		return fmt.Sprintf("%.1f KB", float64(n)/1e3)
	}
	return fmt.Sprintf("%d B", n)
}
