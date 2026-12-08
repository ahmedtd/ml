package flux

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/clip"
	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
)

// goldenLoRAs loads the LoRAs made by python/gen_flux_golden.py lora, at the
// strengths it used.
func goldenLoRAs(t *testing.T) []*LoRA {
	t.Helper()
	var loras []*LoRA
	for _, l := range []struct {
		name     string
		strength float32
	}{{"kohya", 0.8}, {"diffusers", 1}, {"native", -0.5}} {
		path := filepath.Join("../../testdata/golden", "flux_lora_"+l.name+".safetensors")
		if _, err := os.Stat(path); err != nil {
			t.Skipf("%v (generate it with python/gen_flux_golden.py lora)", err)
		}
		lora, err := LoadLoRA(path, l.strength, Dev)
		if err != nil {
			t.Fatal(err)
		}
		loras = append(loras, lora)
	}
	return loras
}

// TestLoRADiTMatchesComfyUI is TestFP8DiTMatchesComfyUI with three LoRAs at
// once, in different formats, against ComfyUI's merged into the weights in
// fp32. They change the output by about a third.
func TestLoRADiTMatchesComfyUI(t *testing.T) {
	testDiT(t, "cyberrealisticFlux_v25.safetensors", "flux_dit_lora.safetensors", false, goldenLoRAs(t)...)
}

// TestBF16LoRADiTMatchesComfyUI is TestLoRADiTMatchesComfyUI in bfloat16.
func TestBF16LoRADiTMatchesComfyUI(t *testing.T) {
	testDiT(t, "cyberrealisticFlux_v25.safetensors", "flux_dit_lora.safetensors", true, goldenLoRAs(t)...)
}

func TestLoRACLIPMatchesComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_dit_lora.safetensors", "lora (python/gen_flux_golden.py)")
	loras := goldenLoRAs(t)
	fh, f, err := openSafeTensors(filepath.Join(fluxDir(t), "text_encoders", "clip_l.safetensors"))
	if err != nil {
		t.Skip(err)
	}
	defer fh.Close()
	m, err := clip.Load(f, clip.CLIPL)
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range loras {
		if err := l.applyCLIP(m); err != nil {
			t.Fatal(err)
		}
	}
	golden.CompareArray(t, ref, "clip.text_model.encoder.layers.0.mlp.fc1", m.Layers[0].FC1.W.Init, 1e-7, 1e-6)
	golden.CompareArray(t, ref, "clip.text_model.encoder.layers.11.self_attn.q_proj", m.Layers[11].Q.W.Init, 1e-7, 1e-6)
}

// TestLoadLoRA checks which files LoadLoRA accepts.
func TestLoadLoRA(t *testing.T) {
	const layer = "lora_unet_single_blocks_0_linear2"
	for _, c := range []struct {
		name    string
		change  func(m map[string]*array.AF32)
		wantErr string // "" if it should load
	}{
		{"kohya", func(m map[string]*array.AF32) {}, ""},
		{"text projection", func(m map[string]*array.AF32) {
			m["lora_te1_text_projection.lora_up.weight"] = array.MakeAF32(768, 2)
		}, ""},
		{"no down", func(m map[string]*array.AF32) { delete(m, layer+".lora_down.weight") }, "lora_down"},
		{"ranks differ", func(m map[string]*array.AF32) { m[layer+".lora_down.weight"] = array.MakeAF32(3, 8) }, "same rank"},
		{"DoRA", func(m map[string]*array.AF32) { m[layer+".dora_scale"] = array.MakeAF32(4, 1) }, "dora_scale"},
		{"T5", func(m map[string]*array.AF32) {
			m["lora_te2_encoder_block_0_layer_0_SelfAttention_q.lora_up.weight"] = array.MakeAF32(4, 2)
		}, "lora_te2"},
		{"another model", func(m map[string]*array.AF32) {
			clear(m)
			m["lora_unet_input_blocks_1_0_in_layers_2.lora_up.weight"] = array.MakeAF32(4, 2)
		}, "aren't supported"},
	} {
		t.Run(c.name, func(t *testing.T) {
			m := map[string]*array.AF32{
				layer + ".lora_up.weight":   array.MakeAF32(4, 2),
				layer + ".lora_down.weight": array.MakeAF32(2, 8),
				layer + ".alpha":            {V: []float32{1}, Shape: []int{1}},
			}
			c.change(m)
			path := filepath.Join(t.TempDir(), "lora.safetensors")
			fh, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := array.WriteSafeTensors(fh, m); err != nil {
				t.Fatal(err)
			}
			if err := fh.Close(); err != nil {
				t.Fatal(err)
			}
			l, err := LoadLoRA(path, 1, Dev)
			if c.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), c.wantErr) {
					t.Errorf("error %v, want %q", err, c.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			ps := l.dit["single_blocks.0.linear2"]
			if len(ps) != 1 || ps[0].scale != 0.5 || ps[0].rank() != 2 {
				t.Errorf("parts %+v, want one of rank 2 with scale 0.5", ps)
			}
			if err := ps[0].check(5, 8); err == nil {
				t.Error("a part with 4 rows fits a weight with 5")
			}
		})
	}
}
