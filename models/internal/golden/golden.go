// Package golden helps model tests compare against reference outputs.
//
// The references for the real checkpoints are in testdata/golden. They were
// computed by the reference implementations (HF transformers, diffusers,
// ComfyUI), in fp32 on the CPU unless a test says otherwise. To keep them
// small, most of their tensors are sampled: a tensor K is stored as
// K.sample (F32), K.index (I32, the increasing flat indices of the sample's
// values in the whole tensor) and K.shape (I32). The sample holds the
// tensor's largest-magnitude values, so that max |golden| is exact, and a
// random sample of the rest; logits are sampled the same way row by row.
// Inputs, and small tensors, are stored whole.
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
	"github.com/ahmedtd/ml/toolbox/vkops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// Dir is the directory of the golden files for the real checkpoints.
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
// named golden file, or skips the test if the checkpoint isn't available.
func OpenInputs(t testing.TB, checkpoint, goldenFile string) (weights, golden *array.SafeTensorsFile) {
	t.Helper()
	g := OpenGolden(t, goldenFile)
	dir := os.Getenv("ML_TEXT_ENCODERS_DIR")
	if dir == "" {
		t.Skip("ML_TEXT_ENCODERS_DIR not set")
	}
	return Open(t, filepath.Join(dir, checkpoint)), g
}

// OpenGolden opens the named golden file in Dir.
func OpenGolden(t testing.TB, goldenFile string) *array.SafeTensorsFile {
	t.Helper()
	return Open(t, filepath.Join(Dir(), goldenFile))
}

// Tensor is a golden tensor: all of its values, or a sample of them.
type Tensor struct {
	Shape []int
	// Index holds the flat indices in the whole tensor of V's values, in
	// increasing order, or is nil if V is the whole tensor.
	Index []int
	V     []float32
}

// Flat returns the flat index in the whole tensor of V[k].
func (g *Tensor) Flat(k int) int {
	if g.Index == nil {
		return k
	}
	return g.Index[k]
}

// At returns the value at flat index i, if g has it.
func (g *Tensor) At(i int) (float32, bool) {
	if g.Index == nil {
		if i < 0 || i >= len(g.V) {
			return 0, false
		}
		return g.V[i], true
	}
	k, ok := slices.BinarySearch(g.Index, i)
	if !ok {
		return 0, false
	}
	return g.V[k], true
}

// Rows splits a (rows, n) tensor into its rows, each of shape (n).
func (g *Tensor) Rows() []*Tensor {
	n := g.Shape[len(g.Shape)-1]
	var out []*Tensor
	for r := range tensor.Size(g.Shape) / n {
		row := &Tensor{Shape: []int{n}}
		if g.Index == nil {
			row.V = g.V[r*n : (r+1)*n]
		} else {
			lo, _ := slices.BinarySearch(g.Index, r*n)
			hi, _ := slices.BinarySearch(g.Index, (r+1)*n)
			row.V = g.V[lo:hi]
			for _, i := range g.Index[lo:hi] {
				row.Index = append(row.Index, i-r*n)
			}
		}
		out = append(out, row)
	}
	return out
}

// Errors returns the largest absolute difference between got, all of a
// tensor's values, and g's, and the largest |value| of g. A NaN in got makes
// the error NaN.
func (g *Tensor) Errors(got []float32) (maxErr, maxAbs float64) {
	for k, w := range g.V {
		d := math.Abs(float64(got[g.Flat(k)] - w))
		if math.IsNaN(d) {
			return d, 0
		}
		maxErr = max(maxErr, d)
		maxAbs = max(maxAbs, math.Abs(float64(w)))
	}
	return maxErr, maxAbs
}

// CompareRow checks got, all of a row's values, such as one step's logits,
// against the golden row want: the largest absolute error must be at most
// rtol * (largest |golden value|).
func CompareRow(t testing.TB, name string, got []float32, want *Tensor, rtol float64) {
	t.Helper()
	if len(got) != want.Shape[0] {
		t.Fatalf("%s: %d values, want %d", name, len(got), want.Shape[0])
	}
	maxErr, maxAbs := want.Errors(got)
	if maxErr > rtol*maxAbs || math.IsNaN(maxErr) {
		t.Errorf("%s: max |err| %.3g, max |golden| %.3g", name, maxErr, maxAbs)
	}
}

// Has reports whether f has the golden tensor key, whole or sampled.
func Has(f *array.SafeTensorsFile, key string) bool {
	_, whole := f.Tensors[key]
	_, sampled := f.Tensors[key+".index"]
	return whole || sampled
}

// Read reads the golden tensor key, whole or sampled.
func Read(t testing.TB, f *array.SafeTensorsFile, key string) *Tensor {
	t.Helper()
	if _, ok := f.Tensors[key+".index"]; !ok {
		a, err := f.ReadAF32(key)
		if err != nil {
			t.Fatalf("golden tensor %s: %v", key, err)
		}
		return &Tensor{Shape: a.Shape, V: a.V}
	}
	a, err := f.ReadAF32(key + ".sample")
	if err != nil {
		t.Fatalf("golden tensor %s: %v", key, err)
	}
	index, _ := Ints(t, f, key+".index")
	shape, _ := Ints(t, f, key+".shape")
	if len(index) != len(a.V) {
		t.Fatalf("golden tensor %s: %d indices for %d values", key, len(index), len(a.V))
	}
	return &Tensor{Shape: shape, Index: index, V: a.V}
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
// a GPU is available.  With $GOLDEN_VULKAN set, it adds vkops, as "vulkan",
// if a Vulkan device is available.  (Not by default: each GPU accelerator
// holds its own copy of a model's weights.)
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
	if os.Getenv("GOLDEN_VULKAN") != "" {
		vacc, err := vkops.NewAccelerator(nil)
		if errors.Is(err, vkops.ErrNoDevice) {
			t.Logf("Skipping Vulkan accelerator: %v", err)
		} else if err != nil {
			t.Fatalf("vkops.NewAccelerator: %v", err)
		} else {
			t.Cleanup(vacc.Close)
			accs["vulkan"] = vacc
		}
	}
	return accs
}

// BF16 returns an accelerator with fast bf16 matrix hardware, vkops's, on
// which language models run prompts in bf16 unless asked not to (see
// llm.PromptBF16), or skips the test if there's none.  It's closed when the
// test ends.
func BF16(t testing.TB) toolbox.Accelerator {
	t.Helper()
	acc, err := vkops.NewAccelerator(nil)
	if err != nil {
		t.Skipf("no Vulkan accelerator: %v", err)
	}
	t.Cleanup(acc.Close)
	if !acc.DeviceInfo().CooperativeMatrix {
		t.Skipf("%s has no bf16 cooperative matrices", acc.DeviceInfo().Name)
	}
	return acc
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
	want := Read(t, golden, key)
	if !slices.Equal(want.Shape, got.Shape) {
		t.Fatalf("%s: shape %v, golden %v", key, got.Shape, want.Shape)
	}
	maxErr, maxAbs := want.Errors(got.V)
	if math.IsNaN(maxErr) {
		t.Fatalf("%s: NaN", key)
	}
	t.Logf("%-18s max |err| %.2e, max |golden| %.4g, relative %.1e", key, maxErr, maxAbs, maxErr/maxAbs)
	if maxErr > atol+rtol*maxAbs {
		t.Errorf("%s: max |err| %g too large (max |golden| %g)", key, maxErr, maxAbs)
	}
}
