package zimage

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/golden"
	"github.com/ahmedtd/ml/toolbox/vkops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// tinyPath has a model with random weights, and ComfyUI's outputs for it.
// tiny is its configuration.
const tinyPath = "testdata/tiny.safetensors"

var tiny = DiTConfig{
	Hidden: 24, Heads: 2, Layers: 3, Refiners: 2,
	LatentChannels: 4, PatchSize: 2, ContextIn: 20, TimeEmbed: 24,
	AxesDim: [3]int{4, 4, 4}, Theta: 256, PadTokens: 8,
}

// prompt_tokens.json is from ComfyUI's tokenization for Z-Image.
func TestPromptTokensMatchComfyUI(t *testing.T) {
	data, err := os.ReadFile("testdata/prompt_tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text string
		IDs  []int
	}
	if err := json.Unmarshal(data, &cases); err != nil || len(cases) == 0 {
		t.Fatalf("%d cases, error %v", len(cases), err)
	}
	for _, c := range cases {
		got, err := promptTokens(c.Text)
		if err != nil || !slices.Equal(got, c.IDs) {
			t.Errorf("promptTokens(%q)\n got %v, %v\nwant %v", c.Text, got, err, c.IDs)
		}
	}
	for _, p := range []string{"a <|endoftext|> b", "embedding:x"} {
		if _, err := promptTokens(p); err == nil {
			t.Errorf("promptTokens(%q) succeeded", p)
		}
	}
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
		if !golden.Has(ref, "trace."+name) {
			return nil
		}
		seen[name] = true
		golden.Compare(t, ref, "trace."+name, v, 0, rtol)
		return nil
	}
	return seen
}

func TestTinyMatchesComfyUI(t *testing.T) {
	ref := golden.Open(t, tinyPath)
	x, txt := read(t, ref, "x"), read(t, ref, "txt")
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			d, err := LoadDiT(acc, tinyPath, tiny)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Close()
			seen := compareTraces(t, d, ref, 1e-5)
			out, err := d.Forward(x, txt, 0.7)
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareArray(t, ref, "out", out, 0, 1e-5)
			if want := 1 + 2*tiny.Refiners + tiny.Layers; len(seen) != want {
				t.Errorf("checked %d activations, want %d", len(seen), want)
			}
			d.Trace = nil

			// Another size in between must not disturb later passes.
			if _, err := d.Forward(array.MakeAF32(4, 8, 4), array.MakeAF32(9, 20), 0.5); err != nil {
				t.Fatal(err)
			}
			sampled, err := Sample(d.Velocity(txt), x, Sigmas(DefaultShift, 5), nil)
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareArray(t, ref, "sampled", sampled, 0, 1e-5)
			if g, ok := acc.(*wgpuops.Accelerator); ok {
				if _, ok := g.AvailableMemory(); ok && d.weights.Kept() != 2*tiny.Refiners+tiny.Layers {
					t.Errorf("%d blocks were kept on the GPU, want all", d.weights.Kept())
				}
			}
		})
	}
}

func TestSigmasMatchComfyUI(t *testing.T) {
	ref := golden.Open(t, tinyPath)
	for name, steps := range map[string]int{"sigmas.5": 5, "sigmas.8": 8} {
		if got, want := Sigmas(DefaultShift, steps), read(t, ref, name).V; !slices.Equal(got, want) {
			t.Errorf("Sigmas(%d) = %v, want %v", steps, got, want)
		}
	}
}

func TestLoadErrors(t *testing.T) {
	acc := golden.Accelerators(t)["simd"]
	for want, change := range map[string]func(c *DiTConfig){
		"exactly 2 layers":          func(c *DiTConfig) { c.Layers = 2 },
		"exactly 3 context_refiner": func(c *DiTConfig) { c.Refiners = 3 },
		"attention.qkv.weight":      func(c *DiTConfig) { c.Hidden = 48 },
	} {
		c := tiny
		change(&c)
		if _, err := LoadDiT(acc, tinyPath, c); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("error %v, want %q", err, want)
		}
	}
}

// TestDiTMatchesComfyUI checks Z-Image-Turbo's transformer against ComfyUI (fp32
// on the CPU), in fp32 and in bf16.
func TestDiTMatchesComfyUI(t *testing.T) {
	dir := os.Getenv("ML_FLUX_DIR")
	if dir == "" {
		t.Skip("ML_FLUX_DIR not set")
	}
	path := filepath.Join(dir, "diffusion_models/z_image_turbo_bf16.safetensors")
	if _, err := os.Stat(path); err != nil {
		t.Skip(err)
	}
	ref := goldendata.Open(t, "zimage_dit.safetensors")
	x, txt := read(t, ref, "x"), read(t, ref, "txt")
	wgpu, ok := golden.Accelerators(t)["wgpu"].(*wgpuops.Accelerator)
	if !ok {
		t.Skip("no GPU")
	}
	for _, c := range []struct {
		name string
		bf16 bool
		rtol float64
	}{{"fp32", false, 1e-3}, {"bf16", true, 0.1}} {
		t.Run(c.name, func(t *testing.T) {
			// Only vkops has bf16 matrix hardware.
			var acc toolbox.Accelerator = wgpu
			if c.bf16 {
				v, err := vkops.NewAccelerator(nil)
				if err != nil {
					t.Skip(err)
				}
				defer v.Close()
				if !v.SetBF16(true) {
					t.Skip("no bf16 matrix hardware")
				}
				acc = v
			}
			d, err := LoadDiT(acc, path, Turbo)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Close()
			compareTraces(t, d, ref, c.rtol)
			for range 2 {
				start := time.Now()
				out, err := d.Forward(x, txt, 0.7)
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("a forward pass took %v; %d blocks are on the GPU", time.Since(start), d.weights.Kept())
				golden.CompareArray(t, ref, "out", out, 0, c.rtol)
				d.Trace = nil
			}
		})
	}
}
