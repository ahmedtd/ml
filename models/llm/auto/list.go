package auto

import (
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/toolbox/gguf"
)

// hfArchs are the architectures that Load supports in Hugging Face's models.
var hfArchs = []string{"qwen3", "qwen4_moe", "gemma4_unified"}

// Available returns the names, as Load takes them with their "hf:" prefix, of
// the models in the Hugging Face cache that it supports, and of the GGUF files
// at the top of the others.
func Available() []string {
	var names []string
	// A cache that can't be read has no models to offer.
	repos, _ := hfhub.List()
	for _, repo := range repos {
		name := "hf:" + repo
		if Check(name) == nil {
			names = append(names, name)
			continue
		}
		for _, file := range ggufFiles(repo) {
			if name := name + "/" + file; Check(name) == nil {
				names = append(names, name)
			}
		}
	}
	return names
}

// ggufFiles returns the names of the GGUF files at the top of a model in the
// Hugging Face cache.
func ggufFiles(repo string) []string {
	dir, err := hfhub.Snapshot(repo)
	if err != nil {
		return nil
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.gguf"))
	var names []string
	for _, p := range paths {
		names = append(names, filepath.Base(p))
	}
	return names
}

// Check returns an error if Load can't load the model called name, because it
// isn't there or isn't supported, without loading it.
func Check(name string) error {
	short := strings.TrimPrefix(name, "hf:")
	if isGGUF(short) {
		path, err := hfhub.File(short)
		if err != nil {
			return err
		}
		f, err := gguf.Open(path)
		if err != nil {
			return err
		}
		defer f.Close()
		if err := checkGGUF(f); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		return nil
	}
	dir, err := hfhub.Resolve(short)
	if err != nil {
		return err
	}
	arch, err := Arch(dir)
	if errors.Is(err, fs.ErrNotExist) {
		if files, _ := filepath.Glob(filepath.Join(dir, "*.gguf")); len(files) > 0 {
			return fmt.Errorf("%s has GGUF files: name one of them, such as %s/%s", name, name, filepath.Base(files[0]))
		}
	}
	if err != nil {
		return err
	}
	if !slices.Contains(hfArchs, arch) {
		return fmt.Errorf("%s: model_type %q isn't supported; %s are", name, arch, strings.Join(hfArchs, ", "))
	}
	return nil
}
