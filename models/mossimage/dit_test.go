package mossimage

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// tinyPath has a transformer with random weights, and what the release's
// pipeline computes with it. It's written by python/gen_mossimage_golden.py
// tiny. tiny is its configuration.
const tinyPath = "testdata/tiny.safetensors"

var tiny = DiTConfig{
	Dim: 32, FFN: 48, Heads: 2, Layers: 4, TextDim: 20, FreqDim: 16,
	LatentChannels: 8, RopeBase: 10000,
}

func read(t *testing.T, f *array.SafeTensorsFile, name string) *array.AF32 {
	t.Helper()
	a, err := f.ReadAF32(name)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// compareTraces makes d check its activations against those in ref, and
// returns the names it has checked so far.
func compareTraces(t *testing.T, d *DiT, ref *array.SafeTensorsFile, rtol float64) map[string]bool {
	seen := map[string]bool{}
	d.Trace = func(name string, v *autograd.Value) error {
		if _, ok := ref.Tensors["trace."+name]; !ok {
			return nil
		}
		seen[name] = true
		golden.Compare(t, ref, "trace."+name, v, 0, rtol)
		return nil
	}
	return seen
}

func TestTinyMatchesPipeline(t *testing.T) {
	ref := golden.Open(t, tinyPath)
	x, txt, neg := read(t, ref, "x"), read(t, ref, "txt"), read(t, ref, "neg")
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			d, err := LoadDiT(acc, tinyPath, tiny)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Close()
			seen := compareTraces(t, d, ref, 1e-5)
			out, err := d.Forward(x, txt, 700)
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareArray(t, ref, "out", out, 0, 1e-5)
			if want := 1 + tiny.Layers; len(seen) != want {
				t.Errorf("checked %d activations, want %d", len(seen), want)
			}
			d.Trace = nil
			skipped, err := d.Forward(x, txt, 700, 1, 2)
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareArray(t, ref, "out_skip", skipped, 0, 1e-5)

			// Another size in between must not disturb later passes.
			if _, err := d.Forward(array.MakeAF32(8, 3, 2), array.MakeAF32(9, 20), 500); err != nil {
				t.Fatal(err)
			}
			sampled, err := Sample(Guided(d.Velocity(txt), d.Velocity(neg, 2), 3), x, Sigmas(DefaultShift, 6), nil)
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareArray(t, ref, "sampled", sampled, 0, 1e-5)
			if g, ok := acc.(*wgpuops.Accelerator); ok {
				if _, ok := g.AvailableMemory(); ok && d.weights.Kept() != tiny.Layers {
					t.Errorf("%d blocks were kept on the GPU, want all", d.weights.Kept())
				}
			}
		})
	}
}

func TestSigmasMatchPipeline(t *testing.T) {
	ref := golden.Open(t, tinyPath)
	for _, steps := range []int{1, 2, 8, 25, 50, 100, 200} {
		got := Sigmas(DefaultShift, steps)
		if want := read(t, ref, fmt.Sprintf("sigmas.%d", steps)).V; !slices.Equal(got, want) {
			t.Errorf("Sigmas(%d, %d)\n got %v\nwant %v", DefaultShift, steps, got, want)
		}
		want := read(t, ref, fmt.Sprintf("timesteps.%d", steps)).V
		for i, s := range got[:len(got)-1] {
			if s*trainingSteps != want[i] {
				t.Errorf("%d steps: timestep %d is %v, want %v", steps, i, s*trainingSteps, want[i])
				break
			}
		}
	}
}

// releaseDir returns the MOSS-Image release's directory, or skips the test.
func releaseDir(t *testing.T) string {
	if d := os.Getenv("ML_MOSS_DIR"); d != "" {
		return d
	}
	d, err := hfhub.Snapshot("OpenMOSS-Team/MOSS-Image-Base")
	if err != nil {
		t.Skip(err)
	}
	return d
}

// TestDiTMatchesPipeline checks the release's transformer against the
// pipeline's in fp32, from python/gen_mossimage_golden.py dit.
func TestDiTMatchesPipeline(t *testing.T) {
	dir := filepath.Join(releaseDir(t), "transformer")
	ref := golden.OpenGolden(t, "mossimage_dit.safetensors", "dit (python/gen_mossimage_golden.py)")
	acc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	defer acc.Close()
	d, err := LoadDiT(acc, dir, Base)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	x, txt := read(t, ref, "x"), read(t, ref, "txt")
	seen := compareTraces(t, d, ref, 1e-4)
	out, err := d.Forward(x, txt, 700)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "out", out, 0, 1e-4)
	if want := 1 + Base.Layers; len(seen) != want {
		t.Errorf("checked %d activations, want %d", len(seen), want)
	}
	d.Trace = nil
	skipped, err := d.Forward(x, txt, 700, 22)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "out_skip22", skipped, 0, 1e-4)
}
