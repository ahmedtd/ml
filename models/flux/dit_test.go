package flux

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/models/internal/stream"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// fluxDir returns $ML_FLUX_DIR (ComfyUI's models directory), or skips the
// test.
func fluxDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("ML_FLUX_DIR")
	if dir == "" {
		t.Skip("ML_FLUX_DIR not set")
	}
	return dir
}

func gpu(t *testing.T) *wgpuops.Accelerator {
	t.Helper()
	acc, err := wgpuops.NewAccelerator(nil)
	if errors.Is(err, wgpuops.ErrNoAdapter) {
		t.Skip(err)
	} else if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(acc.Close)
	return acc
}

// batched adds a leading batch dimension of 1, as the golden tensors have.
func batched(a *array.AF32) *array.AF32 {
	return &array.AF32{V: a.V, Shape: append([]int{1}, a.Shape...)}
}

func TestPackMatchesComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_dit.safetensors", "dit (python/gen_flux_golden.py)")
	x, err := ref.ReadAF32("x")
	if err != nil {
		t.Fatal(err)
	}
	latent := &array.AF32{V: x.V, Shape: x.Shape[1:]}
	packed, err := Pack(latent, 2)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "img_packed", batched(packed), 0, 0)
	back, err := Unpack(packed, 16, 16, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(back.V, latent.V) {
		t.Error("Unpack(Pack(x)) != x")
	}
}

func TestRopeTablesMatchComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_dit.safetensors", "dit (python/gen_flux_golden.py)")
	cos, sin := ropeTables(Dev, 256, 16, 16)
	golden.CompareArray(t, ref, "pe_cos", cos, 1e-6, 0)
	golden.CompareArray(t, ref, "pe_sin", sin, 1e-6, 0)
}

// TestDiTMatchesComfyUI runs Flux-dev on the GPU on a 256x256 image's
// latent, and compares the activations with ComfyUI's, run in fp32 by
// python/gen_flux_golden.py dit.
func TestDiTMatchesComfyUI(t *testing.T) {
	testDiT(t, "flux1-dev.safetensors", "flux_dit.safetensors", false)
}

// TestFP8DiTMatchesComfyUI is TestDiTMatchesComfyUI for a finetune whose
// weights are all F8_E4M3, with prefixed names.
func TestFP8DiTMatchesComfyUI(t *testing.T) {
	testDiT(t, "cyberrealisticFlux_v25.safetensors", "flux_dit_fp8.safetensors", false)
}

// TestBF16DiTMatchesComfyUI is TestFP8DiTMatchesComfyUI with the products in
// bfloat16, still compared with ComfyUI's fp32 activations.
func TestBF16DiTMatchesComfyUI(t *testing.T) {
	testDiT(t, "cyberrealisticFlux_v25.safetensors", "flux_dit_fp8.safetensors", true)
}

func testDiT(t *testing.T, checkpoint, goldenFile string, bf16 bool, loras ...*LoRA) {
	ref := golden.OpenGolden(t, goldenFile, "dit (python/gen_flux_golden.py, with --checkpoint "+checkpoint+" --out "+goldenFile+")")
	path := filepath.Join(fluxDir(t), "diffusion_models", checkpoint)
	if _, err := os.Stat(path); err != nil {
		t.Skip(err)
	}
	acc := gpu(t)
	if bf16 && !acc.SetBF16(true) {
		t.Skip("no bfloat16 hardware")
	}

	start := time.Now()
	d, err := LoadDiT(acc, path, Dev)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	if err := d.SetLoRAs(loras...); err != nil {
		t.Fatal(err)
	}

	read := func(name string) *array.AF32 {
		a, err := ref.ReadAF32(name)
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	x, context, y := read("x"), read("context"), read("y")
	img, err := Pack(&array.AF32{V: x.V, Shape: x.Shape[1:]}, 2)
	if err != nil {
		t.Fatal(err)
	}
	txt := &array.AF32{V: context.V, Shape: context.Shape[1:]}
	vec := &array.AF32{V: y.V, Shape: y.Shape[1:]}
	timestep, guidance := read("timestep").V[0], read("guidance").V[0]

	// Relative tolerances (against each tensor's largest value): float32
	// rounding grows through the blocks, as it does in T5 (see its test).
	tolerance := map[string]float64{
		"img_in": 1e-5, "txt_in": 1e-5, "vec": 1e-5,
		"double.0.img": 1e-4, "double.0.txt": 1e-4,
		"double.1.img": 1e-4, "double.1.txt": 1e-4,
		"double.18.img": 1e-3, "double.18.txt": 1e-3,
		"single.0": 1e-3, "single.1": 1e-3, "single.37": 1e-3,
		"final": 1e-3,
	}
	outTolerance := 1e-3
	if bf16 {
		// About the errors of ComfyUI's model run in bfloat16 throughout,
		// against the same fp32 reference.
		for name := range tolerance {
			tolerance[name] = 1.2e-2
		}
		tolerance["single.37"] = 1.7e-2
		tolerance["final"] = 8.4e-2
		outTolerance = 8.4e-2
	}
	d.Trace = func(name string, v *autograd.Value) error {
		rtol, ok := tolerance[name]
		if !ok {
			return nil
		}
		got := &array.AF32{V: make([]float32, tensor.Size(v.Shape)), Shape: v.Shape}
		if err := v.Get(got); err != nil {
			return err
		}
		if name != "vec" { // vec is (1, width) already
			got = batched(got)
		}
		golden.CompareArray(t, ref, name, got, 0, rtol)
		return nil
	}
	out, err := d.Forward(img, 16, 16, txt, vec, timestep, guidance)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("forward pass took %v (including the first upload)", time.Since(start))

	latent, err := Unpack(out, 16, 16, 2)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "out", batched(latent), 0, outTolerance)

	// The second pass keeps blocks on the GPU, if it can tell how many fit,
	// and the third uses them.
	d.Trace = nil
	for _, pass := range []string{"second", "third"} {
		start = time.Now()
		again, err := d.Forward(img, 16, 16, txt, vec, timestep, guidance)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s forward pass took %v, with %d of %d blocks on the GPU", pass, time.Since(start), d.weights.Kept(), Dev.Depth+Dev.DepthSingle)
		if !slices.Equal(again.V, out.V) {
			t.Errorf("the %s pass's output differs from the first's", pass)
		}
	}
	if _, ok := acc.AvailableMemory(); ok && d.weights.Kept() == 0 {
		t.Error("no blocks were kept on the GPU")
	}

	// Another size starts over.
	small, err := Pack(array.MakeAF32(16, 16, 16), 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Forward(small, 8, 8, txt, vec, timestep, guidance); err != nil {
		t.Fatal(err)
	}
	again, err := d.Forward(img, 16, 16, txt, vec, timestep, guidance)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(again.V, out.V) {
		t.Error("the output differs after a pass at another size")
	}
}

// TestCheckTensors checks which checkpoints LoadDiT accepts, on made-up
// headers.
func TestCheckTensors(t *testing.T) {
	cfg := DiTConfig{Depth: 2, DepthSingle: 2, Guidance: true}
	info := func(dtype string, shape ...int) array.SafeTensorInfo {
		return array.SafeTensorInfo{DType: dtype, Shape: shape}
	}
	for _, c := range []struct {
		name, prefix, dtype string
		change              func(m map[string]array.SafeTensorInfo)
		wantErr             string // "" if it should load
	}{
		{name: "BF16", dtype: "BF16"},
		{name: "prefixed fp8", prefix: "model.diffusion_model.", dtype: "F8_E4M3"},
		{name: "F32", dtype: "F32", wantErr: "only BF16, F16 and F8_E4M3"},
		{name: "unknown prefix", prefix: "x.", dtype: "BF16", wantErr: "not a Flux diffusion model"},
		{name: "schnell", dtype: "BF16", wantErr: "guidance", change: func(m map[string]array.SafeTensorInfo) {
			delete(m, "guidance_in.in_layer.weight")
		}},
		{name: "scaled fp8", dtype: "F8_E4M3", wantErr: "scaled", change: func(m map[string]array.SafeTensorInfo) {
			m["scaled_fp8"] = info("F8_E4M3", 2)
		}},
		{name: "mixed blocks", dtype: "BF16", wantErr: "double_blocks.1.img_attn.qkv.weight is F16", change: func(m map[string]array.SafeTensorInfo) {
			m["double_blocks.1.img_attn.qkv.weight"] = info("F16", 4, 4)
		}},
		{name: "missing block", dtype: "BF16", wantErr: "no tensor single_blocks.1.linear1.weight", change: func(m map[string]array.SafeTensorInfo) {
			delete(m, "single_blocks.1.linear1.weight")
		}},
		{name: "missing tensor", dtype: "BF16", wantErr: "no tensor double_blocks.1.img_attn.qkv.bias", change: func(m map[string]array.SafeTensorInfo) {
			delete(m, "double_blocks.1.img_attn.qkv.bias")
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			m := map[string]array.SafeTensorInfo{}
			for _, name := range []string{"img_in", "guidance_in.in_layer", "double_blocks.0.img_attn.qkv", "double_blocks.1.img_attn.qkv", "single_blocks.0.linear1", "single_blocks.1.linear1"} {
				m[c.prefix+name+".weight"] = info(c.dtype, 4, 4)
				m[c.prefix+name+".bias"] = info(c.dtype, 4)
			}
			if c.change != nil {
				c.change(m)
			}
			d := &DiT{Config: cfg, weights: stream.New(nil, &array.MappedSafeTensors{SafeTensorsFile: &array.SafeTensorsFile{Tensors: m}})}
			err := d.checkTensors()
			if c.wantErr == "" && err != nil || c.wantErr != "" && (err == nil || !strings.Contains(err.Error(), c.wantErr)) {
				t.Errorf("error %v, want %q", err, c.wantErr)
			}
		})
	}
}
