// Package golden helps model tests compare against the reference outputs
// written by python/gen_text_encoder_golden.py.
package golden

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// Dir is the gitignored directory the golden files are written to.
func Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "../../../testdata/golden")
}

// Open opens the safetensors file at path, closing it when the test ends.
func Open(t testing.TB, path string) *array.SafeTensorsFile {
	t.Helper()
	fh, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { fh.Close() })
	f, err := array.OpenSafeTensors(fh)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return f
}

// OpenInputs opens the named checkpoint in $ML_TEXT_ENCODERS_DIR and the
// named golden file, or skips the test if either isn't available.  See
// python/gen_text_encoder_golden.py for the generator subcommand.
func OpenInputs(t testing.TB, checkpoint, goldenFile, subcommand string) (weights, golden *array.SafeTensorsFile) {
	t.Helper()
	g := OpenGolden(t, goldenFile, subcommand)
	dir := os.Getenv("ML_TEXT_ENCODERS_DIR")
	if dir == "" {
		t.Skip("ML_TEXT_ENCODERS_DIR not set")
	}
	return Open(t, filepath.Join(dir, checkpoint)), g
}

// OpenGolden opens the named golden file, or skips the test if it isn't
// available.
func OpenGolden(t testing.TB, goldenFile, subcommand string) *array.SafeTensorsFile {
	t.Helper()
	path := filepath.Join(Dir(), goldenFile)
	if _, err := os.Stat(path); err != nil {
		t.Skipf("%v; run python/gen_text_encoder_golden.py %s", err, subcommand)
	}
	return Open(t, path)
}

// Ints reads an I32 tensor, returning its values and shape.
func Ints(t testing.TB, f *array.SafeTensorsFile, name string) ([]int, []int) {
	t.Helper()
	info, ok := f.Tensors[name]
	if !ok || info.DType != "I32" {
		t.Fatalf("golden tensor %q is missing or not I32", name)
	}
	raw := make([]byte, 4*info.NumElements())
	if err := f.ReadBytes(name, raw); err != nil {
		t.Fatal(err)
	}
	out := make([]int, info.NumElements())
	for i := range out {
		out[i] = int(int32(binary.LittleEndian.Uint32(raw[4*i:])))
	}
	return out, info.Shape
}

// Tokens reads the golden input_ids, (batch, seqLen).
func Tokens(t testing.TB, f *array.SafeTensorsFile) [][]int {
	t.Helper()
	ids, shape := Ints(t, f, "input_ids")
	if len(shape) != 2 {
		t.Fatalf("input_ids has shape %v, want rank 2", shape)
	}
	var out [][]int
	for b := range shape[0] {
		out = append(out, ids[b*shape[1]:(b+1)*shape[1]])
	}
	return out
}

// Prompts reads the prompts the golden outputs are for.
func Prompts(t testing.TB, f *array.SafeTensorsFile) []string {
	t.Helper()
	var prompts []string
	if err := json.Unmarshal([]byte(f.Metadata["prompts"]), &prompts); err != nil {
		t.Fatalf("prompts metadata: %v", err)
	}
	return prompts
}

// Accelerators returns the accelerators to test on: simdops, and wgpuops if
// a GPU is available.
func Accelerators(t testing.TB) map[string]toolbox.Accelerator {
	t.Helper()
	accs := map[string]toolbox.Accelerator{"simd": simdops.Accelerator{}}
	wacc, err := wgpuops.NewAccelerator(nil)
	if errors.Is(err, wgpuops.ErrNoAdapter) {
		t.Logf("Skipping wgpu accelerator: %v", err)
	} else if err != nil {
		t.Fatalf("wgpuops.NewAccelerator: %v", err)
	} else {
		t.Cleanup(wacc.Close)
		accs["wgpu"] = wacc
	}
	return accs
}

// Compare checks v's value against the golden tensor key: the largest
// absolute error must be at most atol + rtol * (largest |golden value|).
// Errors are measured against the largest value, rather than elementwise,
// because float32 rounding errors in a sum scale with its largest terms, and
// transformer activations have a few outlier features far larger than the
// rest.
func Compare(t testing.TB, golden *array.SafeTensorsFile, key string, v *autograd.Value, atol, rtol float64) {
	t.Helper()
	got := &array.AF32{V: make([]float32, tensor.Size(v.Shape)), Shape: v.Shape}
	if err := v.Get(got); err != nil {
		t.Fatalf("%s: %v", key, err)
	}
	CompareArray(t, golden, key, got, atol, rtol)
}

// CompareArray is Compare for a value on the host.
func CompareArray(t testing.TB, golden *array.SafeTensorsFile, key string, got *array.AF32, atol, rtol float64) {
	t.Helper()
	want, err := golden.ReadAF32(key)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(want.Shape, got.Shape) {
		t.Fatalf("%s: shape %v, golden %v", key, got.Shape, want.Shape)
	}
	var maxErr, maxAbs float64
	for i := range want.V {
		d := math.Abs(float64(got.V[i] - want.V[i]))
		if math.IsNaN(d) {
			t.Fatalf("%s.V[%d] = %v, golden %v", key, i, got.V[i], want.V[i])
		}
		maxErr = max(maxErr, d)
		maxAbs = max(maxAbs, math.Abs(float64(want.V[i])))
	}
	t.Logf("%-18s max |err| %.2e, max |golden| %.4g, relative %.1e", key, maxErr, maxAbs, maxErr/maxAbs)
	if maxErr > atol+rtol*maxAbs {
		t.Errorf("%s: max |err| %g too large (max |golden| %g)", key, maxErr, maxAbs)
	}
}
