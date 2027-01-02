package gemma4

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/models/internal/goldendata"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// The references here are HF's, for testdata/shapes.png.

const visionQuestion = "What shapes are in this picture, and what colors are they?"

// testVision is google/gemma-4-12B-it's vision config.
var testVision = &VisionConfig{
	PatchSize: 48, MaxTokens: 280, Positions: 1120, LayerNormEps: 1e-5, RMSNormEps: 1e-6,
	ImageToken: 258880, StartToken: 255999, EndToken: 258882,
}

func shapesImage(t testing.TB) llm.Image {
	data, err := os.ReadFile("testdata/shapes.png")
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestImageSize(t *testing.T) {
	for _, c := range []struct{ h, w, rows, cols int }{
		{700, 1000, 14, 20},
		{48 * 14, 48 * 20, 14, 20},
		{100, 100, 16, 16},
		{1, 1000, 1, 280}, // as tall as can be
		{1000, 10, 167, 1},
		{4000, 3000, 19, 14},
	} {
		rows, cols := imageSize(c.h, c.w, 48, 280)
		if rows != c.rows || cols != c.cols {
			t.Errorf("imageSize(%d, %d) = %d, %d, want %d, %d", c.h, c.w, rows, cols, c.rows, c.cols)
		}
		if rows*cols > 280 {
			t.Errorf("imageSize(%d, %d): %d tokens", c.h, c.w, rows*cols)
		}
	}
}

// TestPrepareImageMatchesHF checks the image's patches against those of
// HF's image processor.  They can't match exactly: its resizing rounds
// differently.
func TestPrepareImageMatchesHF(t *testing.T) {
	ref := goldendata.Open(t, "gemma4_vision.safetensors")
	want := pixels(t, ref)
	positions, _ := golden.Ints(t, ref, "positions")
	m := &Model{vision: &vision{cfg: testVision}}
	p, err := m.PrepareImage(shapesImage(t))
	if err != nil {
		t.Fatal(err)
	}
	img := p.(*Image)
	if !slices.Equal(img.Patches.Shape, want.Shape) {
		t.Fatalf("patches %v, want %v", img.Patches.Shape, want.Shape)
	}
	for i := range img.Rows * img.Cols {
		if x, y := positions[2*i], positions[2*i+1]; x != i%img.Cols || y != i/img.Cols {
			t.Fatalf("patch %d is at (%d, %d), want (%d, %d)", i, i%img.Cols, i/img.Cols, x, y)
		}
	}
	var maxErr, sumErr float64
	for i, w := range want.V {
		d := math.Abs(float64(img.Patches.V[i] - w))
		maxErr, sumErr = max(maxErr, d), sumErr+d
	}
	mean := sumErr / float64(len(want.V))
	t.Logf("pixels: max |err| %.4f, mean %.6f", maxErr, mean)
	if maxErr > 3.0/255 || mean > 0.2/255 {
		t.Errorf("pixels: max |err| %.4f, mean %.6f", maxErr, mean)
	}
	toks := img.Tokens()
	if len(toks) != 282 || toks[0] != testVision.StartToken || toks[281] != testVision.EndToken || toks[1] != testVision.ImageToken {
		t.Errorf("tokens %v...", toks[:3])
	}
}

func TestRenderChatImages(t *testing.T) {
	ref := goldendata.Open(t, "gemma4_vision.safetensors")
	text, _ := golden.Ints(t, ref, "text")
	want := make([]byte, len(text))
	for i, b := range text {
		want[i] = byte(b)
	}
	got, err := RenderChat([]llm.Message{{Role: llm.User, Content: visionQuestion, Images: []llm.Image{shapesImage(t)}}}, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if got != string(want) {
		t.Errorf("RenderChat:\n got %q\nwant %q", got, want)
	}
	if _, err := RenderChat([]llm.Message{{Role: llm.Assistant, Images: []llm.Image{shapesImage(t)}}}, nil, false); err == nil {
		t.Errorf("rendered an assistant's image")
	}
}

// pixels reads HF's patches of the image, which are stored as bytes, 255
// times their values.
func pixels(t *testing.T, ref *array.SafeTensorsFile) *array.AF32 {
	t.Helper()
	info, ok := ref.Tensors["pixels"]
	if !ok || info.DType != "U8" {
		t.Fatal("golden tensor pixels is missing or not U8")
	}
	raw := make([]byte, info.NumElements())
	if err := ref.ReadBytes("pixels", raw); err != nil {
		t.Fatal(err)
	}
	a := array.MakeAF32(info.Shape...)
	for i, b := range raw {
		a.V[i] = float32(b) / 255
	}
	return a
}

// visionModel loads the first 6 layers of google/gemma-4-12B-it.
func visionModel(t *testing.T) *Model {
	dir, err := DefaultDir()
	if err != nil {
		t.Skip(err)
	}
	if _, err := os.Stat(dir); err != nil {
		t.Skip(err)
	}
	acc := golden.Accelerators(t)["wgpu"]
	if acc == nil {
		t.Skip("no GPU")
	}
	m, err := Load(acc, dir, Options{Layers: 6, FP32: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Close)
	if cfg := m.Vision(); cfg == nil || *cfg != *testVision {
		t.Fatalf("vision config %+v, want %+v", cfg, testVision)
	}
	return m
}

// TestVisionMatchesHF runs the first layers of the model on a chat with an
// image, given HF's patches, and checks the image's embeddings and the
// logits against HF's.
func TestVisionMatchesHF(t *testing.T) {
	ref := goldendata.Open(t, "gemma4_vision.safetensors")
	m := visionModel(t)
	img := &Image{Rows: 14, Cols: 20, Patches: pixels(t, ref)}
	emb, err := m.embedImage(img)
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "embeddings", emb, 0, 1e-4)

	tokens, _ := golden.Ints(t, ref, "tokens")
	want := rows(t, ref, "logits")
	prompt := len(tokens) - len(want) + 1
	logits, err := m.AppendImages(tokens[:prompt], []llm.PreparedImage{img})
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range want {
		golden.CompareRow(t, "logits", logits, w, 1e-4)
		if i+1 < len(want) {
			if logits, err = m.Append(tokens[prompt+i : prompt+i+1]); err != nil {
				t.Fatal(err)
			}
		}
	}

	// Again, in small chunks, which must keep the image whole, and after
	// Truncate, which must keep it in the context.
	m.Truncate(0)
	m.chunk = 100
	if _, err := m.AppendImages(tokens[:prompt], []llm.PreparedImage{img}); err != nil {
		t.Fatal(err)
	}
	m.Truncate(prompt - 1)
	if logits, err = m.Append(tokens[prompt-1 : prompt]); err != nil {
		t.Fatal(err)
	}
	golden.CompareRow(t, "logits in chunks", logits, want[0], 1e-4)

	if _, err := m.AppendImages(tokens[:3], []llm.PreparedImage{img}); err == nil {
		t.Errorf("appended an image without its tokens")
	}
}

// TestGGUFVision checks the vision projector next to the GGUF file of ggufPath,
// mmproj-F16.gguf, against HF's embeddings of the image: they're the same weights, differently
// stored.
func TestGGUFVision(t *testing.T) {
	ref := goldendata.Open(t, "gemma4_vision.safetensors")
	path := ggufPath(t)
	projector := filepath.Join(filepath.Dir(path), "mmproj-F16.gguf")
	if _, err := os.Stat(projector); err != nil {
		t.Skip("no vision projector: ", err)
	}
	acc := golden.Accelerators(t)["wgpu"]
	if acc == nil {
		t.Skip("no GPU")
	}
	m, err := LoadGGUF(acc, path, Options{Layers: 1, Projector: projector, FP32: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if cfg := m.Vision(); cfg == nil || *cfg != *testVision {
		t.Fatalf("vision config %+v, want %+v", cfg, testVision)
	}
	emb, err := m.embedImage(&Image{Rows: 14, Cols: 20, Patches: pixels(t, ref)})
	if err != nil {
		t.Fatal(err)
	}
	golden.CompareArray(t, ref, "embeddings", emb, 0, 1e-4)
}
