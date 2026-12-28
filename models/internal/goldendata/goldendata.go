// Package goldendata finds the golden files (see package golden) for the real
// checkpoints, which are in testdata/golden. They were computed by the
// reference implementations (HF transformers, diffusers, ComfyUI), in fp32 on
// the CPU unless a test says otherwise. Most of their tensors are sampled;
// logits are sampled row by row. Inputs, and small tensors, are stored whole.
package goldendata

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// Dir is the directory of the golden files.
func Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "../../../testdata/golden")
}

// Open opens the named golden file in Dir.
func Open(t testing.TB, goldenFile string) *array.SafeTensorsFile {
	t.Helper()
	return golden.Open(t, filepath.Join(Dir(), goldenFile))
}

// OpenInputs opens the named checkpoint in $ML_TEXT_ENCODERS_DIR and the
// named golden file, or skips the test if the checkpoint isn't available.
func OpenInputs(t testing.TB, checkpoint, goldenFile string) (weights, ref *array.SafeTensorsFile) {
	t.Helper()
	ref = Open(t, goldenFile)
	dir := os.Getenv("ML_TEXT_ENCODERS_DIR")
	if dir == "" {
		t.Skip("ML_TEXT_ENCODERS_DIR not set")
	}
	return golden.Open(t, filepath.Join(dir, checkpoint)), ref
}
