package auto

import (
	"os"
	"path/filepath"
	"testing"
)

func TestMaxContext(t *testing.T) {
	for _, tc := range []struct{ asked, longest, want int }{
		{0, 262144, 8192},
		{0, 0, 8192},
		{0, 4096, 4096},
		{LongestContext, 262144, 262144},
		{100000, 262144, 100000},
		{100000, 40960, 40960},
		{100000, 0, 100000},
	} {
		if got, err := (Options{MaxContext: tc.asked}).maxContext(tc.longest); got != tc.want || err != nil {
			t.Errorf("%+v: %d, %v", tc, got, err)
		}
	}
	if _, err := (Options{MaxContext: LongestContext}).maxContext(0); err == nil {
		t.Error("LongestContext, when that isn't known, succeeded")
	}
}

func TestLongestContext(t *testing.T) {
	for config, want := range map[string]int{
		`{"max_position_embeddings": 40960}`:                   40960,
		`{"text_config": {"max_position_embeddings": 262144}}`: 262144,
		`{}`: 0,
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
			t.Fatal(err)
		}
		if got, err := longestContext(dir); got != want || err != nil {
			t.Errorf("%s: %d, %v", config, got, err)
		}
	}
}
