package flux

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// The cases of flux_sampling.safetensors, from ComfyUI's sigmas.
var sigmaCases = []struct {
	width, height, steps int
	node                 bool // whether ComfyUI's ModelSamplingFlux node is used
}{
	{1024, 1024, 20, true},
	{1024, 1024, 20, false},
	{512, 512, 4, true},
	{768, 1344, 28, true},
	{256, 256, 1, true},
	{1360, 768, 50, true},
}

func TestSigmasMatchComfyUI(t *testing.T) {
	ref := goldendata.Open(t, "flux_sampling.safetensors")
	for i, c := range sigmaCases {
		t.Run(fmt.Sprintf("%dx%d_%d_node%v", c.width, c.height, c.steps, c.node), func(t *testing.T) {
			shift := DefaultMaxShift
			if c.node {
				shift = Shift(c.width, c.height, DefaultMaxShift, DefaultBaseShift)
			}
			wantShift, err := ref.ReadAF32(fmt.Sprintf("shift.%d", i))
			if err != nil {
				t.Fatal(err)
			}
			if float32(shift) != wantShift.V[0] {
				t.Errorf("shift %v, want %v", shift, wantShift.V[0])
			}
			want, err := ref.ReadAF32(fmt.Sprintf("sigmas.%d", i))
			if err != nil {
				t.Fatal(err)
			}
			if got := Sigmas(shift, c.steps); !slices.Equal(got, want.V) {
				t.Errorf("sigmas\n got %v\nwant %v", got, want.V)
			}
		})
	}
}

// TestSampleEulerMatchesComfyUI runs the Euler sampler with a stand-in
// model, v = sin(x)*sigma + 0.1x, against ComfyUI's with the same.
func TestSampleEulerMatchesComfyUI(t *testing.T) {
	ref := goldendata.Open(t, "flux_sampling.safetensors")
	read := func(name string) *array.AF32 {
		a, err := ref.ReadAF32(name)
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	sigmas := Sigmas(Shift(1024, 1024, DefaultMaxShift, DefaultBaseShift), 6)
	if want := read("euler.sigmas").V; !slices.Equal(sigmas, want) {
		t.Fatalf("sigmas %v, want %v", sigmas, want)
	}
	noise := read("euler.noise")
	noise.Shape = noise.Shape[1:]
	model := func(x *array.AF32, sigma float32) (*array.AF32, error) {
		v := array.MakeAF32(x.Shape...)
		for i, xi := range x.V {
			// float32 throughout, as PyTorch computes it.
			v.V[i] = float32(math.Sin(float64(xi)))*sigma + 0.1*xi
		}
		return v, nil
	}
	steps := 0
	out, err := SampleEuler(model, noise, sigmas, FluxVAE, func(i int, x *array.AF32) {
		steps++
		golden.CompareArray(t, ref, fmt.Sprintf("euler.x.%d", i), batched(x), 1e-6, 0)
	})
	if err != nil {
		t.Fatal(err)
	}
	if steps != 6 {
		t.Errorf("%d steps, want 6", steps)
	}
	golden.CompareArray(t, ref, "euler.out", batched(out), 1e-6, 0)
}

// TestSampleMatchesComfyUI runs 2 Euler steps of Flux-dev at 256x256 on the
// GPU, and compares with ComfyUI's sampler and DiT in fp32. The conditioning
// is TestDiTMatchesComfyUI's.
func TestSampleMatchesComfyUI(t *testing.T) {
	ref := goldendata.Open(t, "flux_sample.safetensors")
	inputs := goldendata.Open(t, "flux_dit.safetensors")
	dir := fluxDir(t)
	acc := gpu(t)
	d, err := LoadDiT(acc, filepath.Join(dir, "diffusion_models", "flux1-dev.safetensors"), Dev)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	read := func(f *array.SafeTensorsFile, name string) *array.AF32 {
		a, err := f.ReadAF32(name)
		if err != nil {
			t.Fatal(err)
		}
		a.Shape = a.Shape[1:]
		return a
	}
	sigmas := Sigmas(Shift(256, 256, DefaultMaxShift, DefaultBaseShift), 2)
	if want, _ := ref.ReadAF32("sigmas"); !slices.Equal(sigmas, want.V) {
		t.Fatalf("sigmas %v, want %v", sigmas, want.V)
	}
	velocity := d.Velocity(read(inputs, "context"), read(inputs, "y"), 3.5)
	step := 0
	model := func(x *array.AF32, sigma float32) (*array.AF32, error) {
		v, err := velocity(x, sigma)
		if err == nil {
			golden.CompareArray(t, ref, fmt.Sprintf("v.%d", step), batched(v), 0, 1e-3)
		}
		step++
		return v, err
	}
	out, err := SampleEuler(model, read(ref, "noise"), sigmas, FluxVAE, nil)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "out", batched(out), 0, 1e-3)
}
