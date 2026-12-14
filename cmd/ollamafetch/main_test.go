package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/ollama"
)

// fakeRegistry serves one model, gated behind a token as ollama.com's
// registry gates private models, and counts the blob downloads.
type fakeRegistry struct {
	t        *testing.T
	srv      *httptest.Server
	repo     string
	tag      string
	manifest []byte
	blobs    map[string][]byte
	gets     map[string]int
}

func (f *fakeRegistry) add(content []byte) string {
	d := fmt.Sprintf("sha256:%x", sha256.Sum256(content))
	f.blobs[d] = content
	return d
}

func (f *fakeRegistry) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/token" {
		if r.URL.Query().Get("scope") != "repository:"+f.repo+":pull" {
			http.Error(w, "bad scope", http.StatusBadRequest)
			return
		}
		json.NewEncoder(w).Encode(map[string]string{"token": "secret"})
		return
	}
	if r.Header.Get("Authorization") != "Bearer secret" {
		w.Header().Set("WWW-Authenticate", fmt.Sprintf(`Bearer realm="%s/token",service="fake",scope="repository:%s:pull"`, f.srv.URL, f.repo))
		w.WriteHeader(http.StatusUnauthorized)
		return
	}
	prefix := "/v2/" + f.repo + "/"
	rest, ok := strings.CutPrefix(r.URL.Path, prefix)
	switch {
	case !ok:
	case rest == "manifests/"+f.tag:
		w.Write(f.manifest)
		return
	case strings.HasPrefix(rest, "blobs/"):
		d := strings.TrimPrefix(rest, "blobs/")
		b, ok := f.blobs[d]
		if !ok {
			break
		}
		w.Header().Set("Content-Length", fmt.Sprint(len(b)))
		if r.Method == http.MethodGet {
			f.gets[d]++
			w.Write(b)
		}
		return
	}
	http.NotFound(w, r)
}

func TestPull(t *testing.T) {
	store := t.TempDir()
	t.Setenv("OLLAMA_MODELS", store)
	t.Setenv("HOME", t.TempDir()) // no signing key

	f := &fakeRegistry{t: t, repo: "someone/tiny", tag: "q4", blobs: map[string][]byte{}, gets: map[string]int{}}
	f.srv = httptest.NewServer(f)
	defer f.srv.Close()

	weights := f.add([]byte("GGUF weights"))
	template := f.add([]byte("{{ .Prompt }}"))
	config := f.add([]byte(`{"model_format":"gguf","model_family":"tiny"}`))
	gguf, err := json.Marshal(map[string]any{
		"schemaVersion": 2,
		"mediaType":     "application/vnd.docker.distribution.manifest.v2+json",
		"config":        map[string]any{"mediaType": "application/vnd.docker.container.image.v1+json", "digest": config, "size": len(f.blobs[config])},
		"layers": []any{
			map[string]any{"mediaType": "application/vnd.ollama.image.model", "digest": weights, "size": len(f.blobs[weights])},
			map[string]any{"mediaType": "application/vnd.ollama.image.template", "digest": template, "size": len(f.blobs[template])},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ggufDigest := f.add(gguf)
	mlx := f.add([]byte(`{"schemaVersion":2,"layers":[]}`))
	f.manifest = fmt.Appendf(nil, `{"schemaVersion":2,"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[
		{"mediaType":"application/vnd.docker.distribution.manifest.v2+json","digest":%q,"runner":"mlx","format":"safetensors"},
		{"mediaType":"application/vnd.docker.distribution.manifest.v2+json","digest":%q,"runner":"llamacpp","format":"gguf"}]}`, mlx, ggufDigest)

	host := strings.TrimPrefix(f.srv.URL, "http://")
	name := host + "/" + f.repo + ":" + f.tag
	var statuses []string
	status := func(s string) { statuses = append(statuses, s) }
	var last [2]int64
	progress := func(completed, total int64) { last = [2]int64{completed, total} }

	if err := pull(context.Background(), "http://"+name, options{}, status, progress); err == nil {
		t.Fatal("pull over http without -insecure succeeded")
	}
	if err := pull(context.Background(), "http://"+name, options{Insecure: true}, status, progress); err != nil {
		t.Fatalf("pull: %v", err)
	}
	if got, want := strings.Join(statuses, "; "), "pulling manifest; writing manifest; success"; got != want {
		t.Errorf("statuses = %q, want %q", got, want)
	}
	if total := int64(len(f.blobs[weights]) + len(f.blobs[template]) + len(f.blobs[config])); last != [2]int64{total, total} {
		t.Errorf("last progress = %v, want %d of %d", last, total, total)
	}
	if f.gets[mlx] != 0 {
		t.Errorf("downloaded the MLX variant's manifest")
	}

	m, err := ollama.Find(name)
	if err != nil {
		t.Fatalf("Find: %v", err)
	}
	if m.Family != "tiny" || m.Template != "{{ .Prompt }}" {
		t.Errorf("Find = %+v", m)
	}
	if got, err := os.ReadFile(m.Weights); err != nil || string(got) != "GGUF weights" {
		t.Errorf("weights = %q, %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(store, "manifests-v2")); err != nil {
		t.Errorf("no v2 manifest: %v", err)
	}

	// Pulling again downloads nothing new.
	before := maps.Clone(f.gets)
	if err := pull(context.Background(), "http://"+name, options{Insecure: true}, status, progress); err != nil {
		t.Fatalf("second pull: %v", err)
	}
	if !maps.Equal(before, f.gets) {
		t.Errorf("pulling again fetched blobs: %v, then %v", before, f.gets)
	}

	// An updated model replaces the old weights, which are pruned.
	newWeights := f.add([]byte("new GGUF weights"))
	f.manifest = fmt.Appendf(nil, `{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json",
		"config":{"digest":%q,"size":%d},
		"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":%q,"size":%d}]}`,
		config, len(f.blobs[config]), newWeights, len(f.blobs[newWeights]))
	if err := pull(context.Background(), "http://"+name, options{Insecure: true}, status, progress); err != nil {
		t.Fatalf("third pull: %v", err)
	}
	if _, err := os.Stat(m.Weights); !os.IsNotExist(err) {
		t.Errorf("old weights weren't removed: %v", err)
	}
	m, err = ollama.Find(name)
	if err != nil {
		t.Fatalf("Find: %v", err)
	}
	if got, _ := os.ReadFile(m.Weights); string(got) != "new GGUF weights" {
		t.Errorf("weights = %q after the update", got)
	}

	if err := pull(context.Background(), "http://"+host+"/someone/missing", options{Insecure: true}, status, progress); err == nil {
		t.Error("pulling a missing model succeeded")
	}
}
