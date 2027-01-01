// Package ollama finds models in Ollama's local store, as "ollama pull"
// leaves them, and renders chats with their templates as Ollama does.
//
// A model's manifest, at manifests/<host>/<namespace>/<model>/<tag> under
// the store, lists its layers: blobs/sha256-<digest> files holding the
// weights (GGUF), a vision projector, a Go text/template chat template, a
// system prompt, and default parameters (JSON).
package ollama

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// Name is a model's name in Ollama: [host/][namespace/]model[:tag].
type Name struct {
	Host, Namespace, Model, Tag string
}

// ParseName parses a model name, as "ollama pull" takes it.  The host
// defaults to registry.ollama.ai, the namespace to library, and the tag to
// latest.
func ParseName(s string) (Name, error) {
	n := Name{Host: "registry.ollama.ai", Namespace: "library", Tag: "latest"}
	if strings.Contains(s, "@") {
		return Name{}, fmt.Errorf("model name %q: digests aren't supported", s)
	}
	path := s
	if i := strings.LastIndexByte(s, ':'); i > strings.LastIndexByte(s, '/') {
		path, n.Tag = s[:i], s[i+1:]
	}
	parts := strings.Split(path, "/")
	switch len(parts) {
	case 1:
		n.Model = parts[0]
	case 2:
		n.Namespace, n.Model = parts[0], parts[1]
	case 3:
		n.Host, n.Namespace, n.Model = parts[0], parts[1], parts[2]
	default:
		return Name{}, fmt.Errorf("model name %q has too many parts", s)
	}
	for _, p := range []string{n.Host, n.Namespace, n.Model, n.Tag} {
		if p == "" || p == "." || p == ".." || strings.ContainsAny(p, `\`) {
			return Name{}, fmt.Errorf("model name %q is malformed", s)
		}
	}
	return n, nil
}

func (n Name) String() string {
	return n.Host + "/" + n.Namespace + "/" + n.Model + ":" + n.Tag
}

// Stores returns the directories where Ollama may keep models: $OLLAMA_MODELS
// if it's set, or else ~/.ollama/models and, where Ollama runs as a system
// service on Linux, /usr/share/ollama/.ollama/models.
func Stores() []string {
	if d := os.Getenv("OLLAMA_MODELS"); d != "" {
		return []string{d}
	}
	var dirs []string
	if home, err := os.UserHomeDir(); err == nil {
		dirs = append(dirs, filepath.Join(home, ".ollama", "models"))
	}
	return append(dirs, "/usr/share/ollama/.ollama/models")
}

// Model is a model in Ollama's store.
type Model struct {
	Name Name
	// Weights is the path of the model's GGUF file.
	Weights string
	// Projector is the path of its vision projector, if any.
	Projector string
	// Draft is the path of its draft model, a smaller GGUF model for
	// speculative decoding, if any.
	Draft string
	// Family is the model family of its config, such as "gemma4".
	Family string
	// Template is its chat template, if any.
	Template string
	// System is its default system prompt, if any.
	System string
	// Params are its default parameters.
	Params Params
}

// Params are the parameters of a model that Ollama's Modelfiles set and that
// matter here.  Nil fields weren't set.
type Params struct {
	NumCtx        *int     `json:"num_ctx"`
	Temperature   *float64 `json:"temperature"`
	TopK          *int     `json:"top_k"`
	TopP          *float64 `json:"top_p"`
	RepeatPenalty *float64 `json:"repeat_penalty"`
	RepeatLastN   *int     `json:"repeat_last_n"`
	Seed          *int     `json:"seed"`
	Stop          []string `json:"stop"`
	// Other are the parameters not above, by name.
	Other map[string]any `json:"-"`
}

const mediaPrefix = "application/vnd.ollama.image."

// Find finds a model in Ollama's store (see Stores), by its name (see
// ParseName), and reads its template, system prompt and parameters.
func Find(name string) (*Model, error) {
	n, err := ParseName(name)
	if err != nil {
		return nil, err
	}
	var tried []string
	for _, store := range Stores() {
		path := filepath.Join(store, "manifests", n.Host, n.Namespace, n.Model, n.Tag)
		data, err := os.ReadFile(path)
		if errors.Is(err, fs.ErrNotExist) {
			tried = append(tried, path)
			continue
		}
		if err != nil {
			return nil, err
		}
		m, err := parseManifest(store, data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		m.Name = n
		return m, nil
	}
	return nil, fmt.Errorf("model %s isn't in Ollama's store (tried %s); \"ollama pull %s\" fetches it", n, strings.Join(tried, ", "), name)
}

// List returns the names of the models in Ollama's store, in the form that
// people write them: without the host, namespace and tag that ParseName
// assumes, except for the tag of a model that has one.
func List() ([]string, error) {
	seen := map[string]bool{}
	var names []string
	for _, store := range Stores() {
		root := filepath.Join(store, "manifests")
		paths, err := filepath.Glob(filepath.Join(root, "*", "*", "*", "*"))
		if err != nil {
			return nil, err
		}
		for _, path := range paths {
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return nil, err
			}
			parts := strings.Split(filepath.ToSlash(rel), "/")
			name := parts[2] + ":" + parts[3]
			if parts[0] != "registry.ollama.ai" {
				name = parts[0] + "/" + parts[1] + "/" + name
			} else if parts[1] != "library" {
				name = parts[1] + "/" + name
			}
			if !seen[name] && !strings.HasPrefix(parts[3], ".") {
				seen[name] = true
				names = append(names, name)
			}
		}
	}
	return names, nil
}

type layer struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
}

func parseManifest(store string, data []byte) (*Model, error) {
	var manifest struct {
		Config layer   `json:"config"`
		Layers []layer `json:"layers"`
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		return nil, err
	}
	blob := func(l layer) (string, error) {
		algo, hex, ok := strings.Cut(l.Digest, ":")
		if !ok || algo != "sha256" || strings.ContainsAny(hex, `/\.`) {
			return "", fmt.Errorf("digest %q is malformed", l.Digest)
		}
		return filepath.Join(store, "blobs", "sha256-"+hex), nil
	}
	text := func(l layer) (string, error) {
		path, err := blob(l)
		if err != nil {
			return "", err
		}
		data, err := os.ReadFile(path)
		return string(data), err
	}

	m := &Model{}
	if manifest.Config.Digest != "" {
		s, err := text(manifest.Config)
		if err != nil {
			return nil, err
		}
		var config struct {
			Family string `json:"model_family"`
		}
		if err := json.Unmarshal([]byte(s), &config); err != nil {
			return nil, fmt.Errorf("config: %w", err)
		}
		m.Family = config.Family
	}
	for _, l := range manifest.Layers {
		kind, ok := strings.CutPrefix(l.MediaType, mediaPrefix)
		if !ok {
			continue // such as a copy of the manifest
		}
		var err error
		switch kind {
		case "model":
			if m.Weights != "" {
				return nil, fmt.Errorf("more than one model layer")
			}
			m.Weights, err = blob(l)
		case "projector":
			m.Projector, err = blob(l)
		case "draft":
			m.Draft, err = blob(l)
		case "template":
			m.Template, err = text(l)
		case "system":
			m.System, err = text(l)
		case "params":
			var s string
			if s, err = text(l); err == nil {
				m.Params, err = parseParams([]byte(s))
			}
		case "adapter":
			err = fmt.Errorf("LoRA adapters aren't supported")
		case "messages":
			err = fmt.Errorf("preset messages aren't supported")
		case "license":
		default:
			err = fmt.Errorf("layers of type %s aren't supported", l.MediaType)
		}
		if err != nil {
			return nil, err
		}
	}
	if m.Weights == "" {
		return nil, fmt.Errorf("no model layer")
	}
	return m, nil
}

func parseParams(data []byte) (Params, error) {
	var p Params
	if err := json.Unmarshal(data, &p); err != nil {
		return Params{}, fmt.Errorf("params: %w", err)
	}
	if err := json.Unmarshal(data, &p.Other); err != nil {
		return Params{}, fmt.Errorf("params: %w", err)
	}
	for _, known := range []string{"num_ctx", "temperature", "top_k", "top_p", "repeat_penalty", "repeat_last_n", "seed", "stop"} {
		delete(p.Other, known)
	}
	return p, nil
}
