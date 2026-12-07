package flux

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// TestEncodeMatchesComfyUI checks Encode against ComfyUI's own
// CLIPTextEncodeFlux, run in fp32 on the CPU by
// python/gen_text_encoder_golden.py flux. The cases cover prompt weights,
// CLIP chunking, a T5 prompt longer than 256 tokens, and separate prompts.
func TestEncodeMatchesComfyUI(t *testing.T) {
	ref := golden.OpenGolden(t, "flux_conditioning.safetensors", "flux")
	dir := os.Getenv("ML_TEXT_ENCODERS_DIR")
	if dir == "" {
		t.Skip("ML_TEXT_ENCODERS_DIR not set")
	}
	var cases []struct {
		CLIP     string  `json:"clip_l"`
		T5       string  `json:"t5xxl"`
		Guidance float32 `json:"guidance"`
	}
	if err := json.Unmarshal([]byte(ref.Metadata["cases"]), &cases); err != nil {
		t.Fatal(err)
	}

	// T5-XXL only fits on the GPU in reasonable time.
	acc, err := wgpuops.NewAccelerator(nil)
	if errors.Is(err, wgpuops.ErrNoAdapter) {
		t.Skip(err)
	} else if err != nil {
		t.Fatal(err)
	}
	defer acc.Close()

	enc, err := LoadTextEncoders(acc, filepath.Join(dir, "clip_l.safetensors"), filepath.Join(dir, "t5xxl_fp16.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()

	for i, c := range cases {
		t.Run(strconv.Itoa(i), func(t *testing.T) {
			cond, err := enc.Encode(c.CLIP, c.T5, c.Guidance)
			if err != nil {
				t.Fatal(err)
			}
			if cond.Guidance != c.Guidance {
				t.Errorf("Guidance = %v, want %v", cond.Guidance, c.Guidance)
			}
			compare(t, ref, "vec."+strconv.Itoa(i), cond.Vec, 1e-3, 1e-5)
			// See models/t5's test for this tolerance: float32 rounding of
			// T5's 2e5-scale activations, amplified by its final norm.
			compare(t, ref, "txt."+strconv.Itoa(i), cond.Txt, 0, 5e-4)
		})
	}
}

// compare compares got against a golden tensor that has a leading batch
// dimension of 1.
func compare(t *testing.T, ref *array.SafeTensorsFile, key string, got *array.AF32, atol, rtol float64) {
	t.Helper()
	golden.CompareArray(t, ref, key, &array.AF32{V: got.V, Shape: append([]int{1}, got.Shape...)}, atol, rtol)
}
