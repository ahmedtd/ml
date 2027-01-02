package hfhub

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFile(t *testing.T) {
	hub := t.TempDir()
	t.Setenv("HF_HUB_CACHE", hub)
	write := func(path, data string) string {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	repo := filepath.Join(hub, "models--org--name")
	write(filepath.Join(repo, "refs/main"), "abc\n")
	top := write(filepath.Join(repo, "snapshots/abc/a.gguf"), "")
	nested := write(filepath.Join(repo, "snapshots/abc/BF16/b.gguf"), "")
	write(filepath.Join(repo, "snapshots/other.gguf"), "")
	for name, want := range map[string]string{
		"org/name/a.gguf":        top,
		"org/name/BF16/b.gguf":   nested,
		nested:                   nested,
		"org/name/missing.gguf":  "",
		"org/name/../other.gguf": "",
		"org/missing/a.gguf":     "",
		"org/a.gguf":             "",
		"../name/a.gguf":         "",
		"/org/name/a.gguf":       "",
	} {
		if got, err := File(name); got != want || (err == nil) != (want != "") {
			t.Errorf("File(%q) = %q, %v, want %q", name, got, err, want)
		}
	}
}
