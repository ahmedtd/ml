package auto

import (
	"fmt"
	"slices"
	"strings"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/ollama"
	"github.com/ahmedtd/ml/toolbox/gguf"
)

// The architectures that Load supports, in Hugging Face's models and in
// Ollama's.
var (
	hfArchs     = []string{"qwen3", "qwen4_moe", "gemma4_unified"}
	ollamaArchs = []string{"gemma4"}
)

// Available returns the names, as Load takes them, of the models in the
// Hugging Face cache and in Ollama's store whose architectures it supports.
// Each has its "hf:" or "ollama:" prefix.
func Available() []string {
	var names []string
	// A store that can't be read has no models to offer.
	repos, _ := hfhub.List()
	for _, repo := range repos {
		if name := "hf:" + repo; Check(name) == nil {
			names = append(names, name)
		}
	}
	oms, _ := ollama.List()
	for _, om := range oms {
		if name := "ollama:" + om; Check(name) == nil {
			names = append(names, name)
		}
	}
	return names
}

// Check returns an error if Load can't load the model called name, because it
// isn't there or its architecture isn't supported, without loading it.
func Check(name string) error {
	if rest, ok := strings.CutPrefix(name, "ollama:"); ok {
		om, err := ollama.Find(rest)
		if err != nil {
			return err
		}
		f, err := gguf.Open(om.Weights)
		if err != nil {
			return err
		}
		defer f.Close()
		arch, _ := f.String("general.architecture")
		if !slices.Contains(ollamaArchs, arch) {
			return fmt.Errorf("%s: architecture %q isn't supported; %s is", rest, arch, strings.Join(ollamaArchs, ", "))
		}
		return nil
	}
	dir, err := hfhub.Resolve(strings.TrimPrefix(name, "hf:"))
	if err != nil {
		return err
	}
	arch, err := Arch(dir)
	if err != nil {
		return err
	}
	if !slices.Contains(hfArchs, arch) {
		return fmt.Errorf("%s: model_type %q isn't supported; %s are", name, arch, strings.Join(hfArchs, ", "))
	}
	return nil
}
