package ollama

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ahmedtd/ml/models/llm"
)

func TestParseName(t *testing.T) {
	for _, c := range []struct {
		in, want string
	}{
		{"gemma3", "registry.ollama.ai/library/gemma3:latest"},
		{"gemma3:4b", "registry.ollama.ai/library/gemma3:4b"},
		{"gemma4:12b", "registry.ollama.ai/library/gemma4:12b"},
		{"library/gemma4:12b", "registry.ollama.ai/library/gemma4:12b"},
		{"library/gemma4", "registry.ollama.ai/library/gemma4:latest"},
		{"hf.co/org/model:Q4_K_M", "hf.co/org/model:Q4_K_M"},
		{"localhost:5000/ns/m", "localhost:5000/ns/m:latest"},
	} {
		n, err := ParseName(c.in)
		if err != nil {
			t.Errorf("ParseName(%q): %v", c.in, err)
			continue
		}
		if n.String() != c.want {
			t.Errorf("ParseName(%q) = %s, want %s", c.in, n, c.want)
		}
	}
	for _, bad := range []string{"", "a/b/c/d", "a/../b", "m:", "m@sha256:00"} {
		if n, err := ParseName(bad); err == nil {
			t.Errorf("ParseName(%q) = %s, want an error", bad, n)
		}
	}
}

// A Modelfile's Go template for Gemma 4, which pre-fills the reply's (empty)
// reasoning, as some community Gemma 4 models have.
const gemmaTemplate = `{{- if .System }}<|turn>system
{{ .System }}<turn|>
{{ end }}{{- range $i, $_ := .Messages }}{{- $last := eq (len (slice $.Messages $i)) 1 -}}{{- if eq .Role "user" }}<|turn>user
{{ .Content }}<turn|>
{{ else if eq .Role "assistant" }}<|turn>model
<|channel>thought
<channel|>{{ if .Content }}{{ .Content }}{{ end }}{{ if not $last }}<turn|>
{{ end }}{{ end }}{{- if and (ne .Role "assistant") $last }}<|turn>model
<|channel>thought
<channel|>{{ end }}{{ end }}`

func TestFindAndRender(t *testing.T) {
	store := t.TempDir()
	t.Setenv("OLLAMA_MODELS", store)
	blob := func(digest, content string) {
		path := filepath.Join(store, "blobs", "sha256-"+digest)
		os.MkdirAll(filepath.Dir(path), 0o755)
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	blob("c0", `{"model_format":"gguf","model_family":"gemma4"}`)
	blob("m0", "GGUF")
	blob("t0", gemmaTemplate)
	blob("s0", "Be brief.")
	blob("p0", `{"num_ctx":65536,"repeat_penalty":1.12,"stop":["<|turn>","<turn|>"],"temperature":0.6,"top_k":40,"top_p":0.92,"mirostat":0}`)
	manifest := `{"schemaVersion":2,"config":{"digest":"sha256:c0"},"layers":[
		{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:m0"},
		{"mediaType":"application/vnd.ollama.image.template","digest":"sha256:t0"},
		{"mediaType":"application/vnd.ollama.image.system","digest":"sha256:s0"},
		{"mediaType":"application/vnd.ollama.image.params","digest":"sha256:p0"},
		{"mediaType":"application/vnd.ollama.image.draft","digest":"sha256:d0"},
		{"mediaType":"application/vnd.ollama.manifest.list.v2+json","digest":"sha256:l0"},
		{"mediaType":"application/vnd.docker.distribution.manifest.v2+json","digest":"sha256:x0"}]}`
	dir := filepath.Join(store, "manifests", "registry.ollama.ai", "someone", "model")
	os.MkdirAll(dir, 0o755)
	if err := os.WriteFile(filepath.Join(dir, "12b"), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := Find("someone/model"); err == nil {
		t.Errorf("found someone/model:latest, which isn't there")
	}
	m, err := Find("someone/model:12b")
	if err != nil {
		t.Fatal(err)
	}
	if m.Weights != filepath.Join(store, "blobs", "sha256-m0") || m.Draft != filepath.Join(store, "blobs", "sha256-d0") || m.Family != "gemma4" || m.System != "Be brief." {
		t.Errorf("model %+v", m)
	}
	p := m.Params
	if *p.NumCtx != 65536 || *p.RepeatPenalty != 1.12 || *p.TopK != 40 || p.RepeatLastN != nil || len(p.Stop) != 2 || len(p.Other) != 1 {
		t.Errorf("params %+v", p)
	}

	tmpl, err := m.ChatTemplate()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		msgs []llm.Message
		want string
	}{{
		[]llm.Message{{Role: llm.User, Content: "Hi"}},
		"<|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
	}, {
		[]llm.Message{
			{Role: llm.System, Content: "Be long."},
			{Role: llm.User, Content: "Hi"},
			{Role: llm.User, Content: "there"},
			{Role: llm.Assistant, Content: "Hello."},
			{Role: llm.User, Content: "Bye"},
		},
		"<|turn>system\nBe long.<turn|>\n<|turn>user\nHi\n\nthere<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Hello.<turn|>\n" +
			"<|turn>user\nBye<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
	}} {
		got, err := tmpl.Render(c.msgs, false)
		if err != nil {
			t.Fatal(err)
		}
		if got != c.want {
			t.Errorf("Render:\n got %q\nwant %q", got, c.want)
		}
	}

	m.Template = "{{ .System }} {{ .Prompt }}"
	if _, err := m.ChatTemplate(); err == nil {
		t.Errorf("a legacy template parsed")
	}
}

func TestPrefersGGUFTemplate(t *testing.T) {
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	m := &Model{Template: gemmaTemplate}
	// Gemma 4's own template has tools, which the Go template hasn't.
	jinja := `{%- if tools -%}<|tool>{%- endif -%}{%- if message['tool_calls'] -%}{%- endif -%}<|tool_response>`
	if !m.PrefersGGUFTemplate(jinja) {
		t.Errorf("Ollama prefers a GGUF template with tools")
	}
	if m.PrefersGGUFTemplate("{{ messages }}") {
		t.Errorf("Ollama prefers the Go template when the GGUF's offers nothing more")
	}
	if m.PrefersGGUFTemplate("") {
		t.Errorf("there's no GGUF template to prefer")
	}
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	if m.PrefersGGUFTemplate(jinja) {
		t.Errorf("OLLAMA_GO_TEMPLATE=1 chooses the Go template")
	}
}
