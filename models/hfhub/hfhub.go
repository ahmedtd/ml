// Package hfhub finds models in the Hugging Face cache.
package hfhub

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Snapshot returns the directory of the main branch of a model in the
// Hugging Face cache, such as "Qwen/Qwen3-4B", as "hf download" leaves it.
// The cache is $HF_HUB_CACHE, or $HF_HOME/hub, or ~/.cache/huggingface/hub.
func Snapshot(repo string) (string, error) {
	hub, err := cache()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(hub, "models--"+strings.ReplaceAll(repo, "/", "--"))
	// refs/main names the snapshot of the main branch.
	ref, err := os.ReadFile(filepath.Join(dir, "refs/main"))
	if err != nil {
		return "", fmt.Errorf("%s isn't in the Hugging Face cache (hf download %s): %w", repo, repo, err)
	}
	return filepath.Join(dir, "snapshots", strings.TrimSpace(string(ref))), nil
}

// cache returns the Hugging Face cache's directory.
func cache() (string, error) {
	if hub := os.Getenv("HF_HUB_CACHE"); hub != "" {
		return hub, nil
	}
	home := os.Getenv("HF_HOME")
	if home == "" {
		h, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		home = filepath.Join(h, ".cache/huggingface")
	}
	return filepath.Join(home, "hub"), nil
}

// List returns the names of the models in the Hugging Face cache whose main
// branch is there, in order.
func List() ([]string, error) {
	hub, err := cache()
	if err != nil {
		return nil, err
	}
	dirs, err := filepath.Glob(filepath.Join(hub, "models--*", "refs", "main"))
	if err != nil {
		return nil, err
	}
	var repos []string
	for _, d := range dirs {
		name := strings.TrimPrefix(filepath.Base(filepath.Dir(filepath.Dir(d))), "models--")
		// An organization's name can't have "--" in it.
		repos = append(repos, strings.Replace(name, "--", "/", 1))
	}
	return repos, nil
}

// Resolve returns the directory of a model: name itself, if it's a
// directory, or else the snapshot of a Hugging Face model, such as
// "Qwen/Qwen3-4B", in the Hugging Face cache.
func Resolve(name string) (string, error) {
	if st, err := os.Stat(name); err == nil && st.IsDir() {
		return name, nil
	}
	if strings.Count(name, "/") != 1 || strings.HasPrefix(name, ".") || filepath.IsAbs(name) {
		return "", fmt.Errorf("%s is neither a directory nor a Hugging Face model, such as Qwen/Qwen3-4B", name)
	}
	return Snapshot(name)
}

// File returns the path of a file of a model in the Hugging Face cache, by the
// model's name and the file's path in it, such as
// "unsloth/gemma-4-12b-it-GGUF/gemma-4-12b-it-Q4_K_S.gguf".  name can also be
// the path of a file itself.
func File(name string) (string, error) {
	if st, err := os.Stat(name); err == nil && st.Mode().IsRegular() {
		return name, nil
	}
	parts := strings.SplitN(name, "/", 3)
	if len(parts) != 3 || strings.HasPrefix(name, ".") || !filepath.IsLocal(name) || !filepath.IsLocal(parts[2]) {
		return "", fmt.Errorf("%s is neither a file nor one of a Hugging Face model, such as unsloth/gemma-4-12b-it-GGUF/gemma-4-12b-it-Q4_K_S.gguf", name)
	}
	repo := parts[0] + "/" + parts[1]
	dir, err := Snapshot(repo)
	if err != nil {
		return "", err
	}
	path := filepath.Join(dir, parts[2])
	if _, err := os.Stat(path); err != nil {
		return "", fmt.Errorf("%s isn't in the Hugging Face cache (hf download %s %s): %w", name, repo, parts[2], err)
	}
	return path, nil
}
