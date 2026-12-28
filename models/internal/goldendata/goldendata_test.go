package goldendata

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/golden"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestGoldenFiles checks that every sampled tensor in Dir is well formed,
// and that its rows split it.
func TestGoldenFiles(t *testing.T) {
	paths, err := filepath.Glob(filepath.Join(Dir(), "*.safetensors"))
	if err != nil || len(paths) == 0 {
		t.Fatalf("no golden files: %v", err)
	}
	for _, path := range paths {
		t.Run(filepath.Base(path), func(t *testing.T) {
			f := golden.Open(t, path)
			for name := range f.Tensors {
				key, ok := strings.CutSuffix(name, ".index")
				if !ok {
					continue
				}
				g := golden.Read(t, f, key)
				size := tensor.Size(g.Shape)
				for k, i := range g.Index {
					if i < 0 || i >= size || k > 0 && i <= g.Index[k-1] {
						t.Fatalf("%s: index %d is %d, after %d, of %d", key, k, i, g.Index[max(k-1, 0)], size)
					}
					if v, ok := g.At(i); !ok || v != g.V[k] {
						t.Fatalf("%s: At(%d) = %v, %v, want %v", key, i, v, ok, g.V[k])
					}
				}
				n := 0
				for _, row := range g.Rows() {
					n += len(row.V)
				}
				if n != len(g.V) {
					t.Errorf("%s: rows have %d values, want %d", key, n, len(g.V))
				}
			}
		})
	}
}
