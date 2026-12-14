package gemma4

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/models/internal/golden"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/ollama"
	"github.com/ahmedtd/ml/toolbox/array"
)

// The references here are written by python/gen_gemma4_golden.py vision,
// from testdata/shapes.png.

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
	ref := golden.OpenGolden(t, "gemma4_vision.safetensors", "vision")
	want, err := ref.ReadAF32("pixels")
	if err != nil {
		t.Fatal(err)
	}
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
	ref := golden.OpenGolden(t, "gemma4_vision.safetensors", "vision")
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

// compareRows checks embeddings against a reference, to within rtol of its
// largest magnitude.
func compareRows(t *testing.T, name string, got, want *array.AF32, rtol float64) {
	t.Helper()
	if !slices.Equal(got.Shape, want.Shape) {
		t.Fatalf("%s: shape %v, want %v", name, got.Shape, want.Shape)
	}
	var maxErr, maxAbs float64
	for i := range want.V {
		maxErr = max(maxErr, math.Abs(float64(got.V[i]-want.V[i])))
		maxAbs = max(maxAbs, math.Abs(float64(want.V[i])))
	}
	t.Logf("%s: max |err| %.3g, max |value| %.3g", name, maxErr, maxAbs)
	if maxErr > rtol*maxAbs || math.IsNaN(maxErr) {
		t.Errorf("%s: max |err| %.3g, max |value| %.3g", name, maxErr, maxAbs)
	}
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
	m, err := Load(acc, dir, Options{Layers: 6})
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
	ref := golden.OpenGolden(t, "gemma4_vision.safetensors", "vision")
	m := visionModel(t)
	pixels, err := ref.ReadAF32("pixels")
	if err != nil {
		t.Fatal(err)
	}
	img := &Image{Rows: 14, Cols: 20, Patches: pixels}
	emb, err := m.embedImage(img)
	if err != nil {
		t.Fatal(err)
	}
	wantEmb, err := ref.ReadAF32("embeddings")
	if err != nil {
		t.Fatal(err)
	}
	compareRows(t, "embeddings", emb, wantEmb, 1e-4)

	tokens, _ := golden.Ints(t, ref, "tokens")
	want := rows(t, ref, "logits")
	prompt := len(tokens) - len(want) + 1
	logits, err := m.AppendImages(tokens[:prompt], []llm.PreparedImage{img})
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range want {
		compareLogits(t, "logits", logits, w, 1e-4)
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
	compareLogits(t, "logits in chunks", logits, want[0], 1e-4)

	if _, err := m.AppendImages(tokens[:3], []llm.PreparedImage{img}); err == nil {
		t.Errorf("appended an image without its tokens")
	}
}

// TestGGUFVision checks the vision projector of Ollama's gemma4:12b against
// HF's embeddings of the image: they're the same weights, differently
// stored.
func TestGGUFVision(t *testing.T) {
	ref := golden.OpenGolden(t, "gemma4_vision.safetensors", "vision")
	om, err := ollama.Find("gemma4:12b")
	if err != nil || om.Projector == "" {
		t.Skip("no gemma4:12b in Ollama's store")
	}
	acc := golden.Accelerators(t)["wgpu"]
	if acc == nil {
		t.Skip("no GPU")
	}
	m, err := LoadGGUF(acc, om.Weights, Options{Layers: 1, Projector: om.Projector})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if cfg := m.Vision(); cfg == nil || *cfg != *testVision {
		t.Fatalf("vision config %+v, want %+v", cfg, testVision)
	}
	pixels, err := ref.ReadAF32("pixels")
	if err != nil {
		t.Fatal(err)
	}
	emb, err := m.embedImage(&Image{Rows: 14, Cols: 20, Patches: pixels})
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.ReadAF32("embeddings")
	if err != nil {
		t.Fatal(err)
	}
	compareRows(t, "embeddings", emb, want, 1e-4)
}
