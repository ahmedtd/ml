package accel

import (
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/simdops"
)

func TestOpenNamed(t *testing.T) {
	for _, name := range Names {
		t.Run(name, func(t *testing.T) {
			acc, closeFn, desc, err := Open(name, nil)
			if err != nil {
				// Not every machine has a GPU; simd always works.
				if name == "simd" {
					t.Fatal(err)
				}
				t.Skip(err)
			}
			defer closeFn()
			if acc == nil || !strings.HasPrefix(desc, name+" (") {
				t.Errorf("Open(%q) gave %T, described as %q", name, acc, desc)
			}
		})
	}
}

func TestOpenUnknown(t *testing.T) {
	if _, _, _, err := Open("cuda", nil); err == nil || !strings.Contains(err.Error(), "unknown accelerator") {
		t.Errorf("Open(cuda) gave error %v, want an unknown accelerator", err)
	}
}

// TestOpenAuto checks that Auto opens the first of Names that opens on its
// own, and reports why it skipped the others.
func TestOpenAuto(t *testing.T) {
	var skipped []string
	acc, closeFn, desc, err := Open(Auto, func(format string, args ...any) { skipped = append(skipped, format) })
	if err != nil {
		t.Fatal(err)
	}
	defer closeFn()
	chosen, _, _ := strings.Cut(desc, " ")
	if len(skipped) != max(0, indexOf(chosen)) {
		t.Errorf("chose %s after %d messages about skipped accelerators", desc, len(skipped))
	}
	if chosen == "simd" {
		if _, ok := acc.(simdops.Accelerator); !ok {
			t.Errorf("simd is a %T", acc)
		}
	}
	t.Logf("chose %s", desc)
}

func indexOf(name string) int {
	for i, n := range Names {
		if n == name {
			return i
		}
	}
	return -1
}
