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
	hub := os.Getenv("HF_HUB_CACHE")
	if hub == "" {
		home := os.Getenv("HF_HOME")
		if home == "" {
			h, err := os.UserHomeDir()
			if err != nil {
				return "", err
			}
			home = filepath.Join(h, ".cache/huggingface")
		}
		hub = filepath.Join(home, "hub")
	}
	dir := filepath.Join(hub, "models--"+strings.ReplaceAll(repo, "/", "--"))
	// refs/main names the snapshot of the main branch.
	ref, err := os.ReadFile(filepath.Join(dir, "refs/main"))
	if err != nil {
		return "", fmt.Errorf("%s isn't in the Hugging Face cache (hf download %s): %w", repo, repo, err)
	}
	return filepath.Join(dir, "snapshots", strings.TrimSpace(string(ref))), nil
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
