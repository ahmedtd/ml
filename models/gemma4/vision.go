package gemma4

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	_ "image/gif" // for image.Decode
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/gguf"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Gemma 4 sees images without a vision encoder: each square of PatchSize
// pixels of an image becomes a token, whose embedding is computed from its
// pixels alone, by a "vision embedder" (LayerNorm, a linear layer,
// LayerNorm, a learned embedding of the square's column and row, LayerNorm,
// RMSNorm and a linear layer to the model's width).  The tokens are put in
// the context between StartToken and EndToken, in place of ImageTokens'
// embeddings.  In the sliding layers, an image's tokens attend to each other
// both ways; elsewhere attention is causal, as for text.

// VisionConfig is the shape of a Gemma 4 model's image input.
type VisionConfig struct {
	// PatchSize is the side of the square of pixels of each image token.
	PatchSize int
	// MaxTokens is the most tokens of an image: larger ones are shrunk.
	MaxTokens int
	// Positions is the number of rows and of columns of tokens that have
	// position embeddings.
	Positions int
	// LayerNormEps and RMSNormEps are the embedder's norms' epsilons.
	LayerNormEps, RMSNormEps float32
	// ImageToken stands for each of an image's tokens, between StartToken
	// and EndToken.
	ImageToken, StartToken, EndToken int
}

// loadVisionConfig reads the vision config from a model directory's
// config.json, or returns nil if it has none.
func loadVisionConfig(dir string) (*VisionConfig, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var file struct {
		ImageTokenID int `json:"image_token_id"`
		BOITokenID   int `json:"boi_token_id"`
		EOITokenID   int `json:"eoi_token_id"`
		VisionConfig *struct {
			ModelType      string  `json:"model_type"`
			ModelPatchSize int     `json:"model_patch_size"`
			NumSoftTokens  int     `json:"num_soft_tokens"`
			MMPosembSize   int     `json:"mm_posemb_size"`
			RMSNormEps     float32 `json:"rms_norm_eps"`
		} `json:"vision_config"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Join(dir, "config.json"), err)
	}
	v := file.VisionConfig
	if v == nil {
		return nil, nil
	}
	if v.ModelType != "gemma4_unified_vision" {
		return nil, fmt.Errorf("vision model_type %q isn't supported; gemma4_unified_vision is", v.ModelType)
	}
	return &VisionConfig{
		PatchSize: v.ModelPatchSize, MaxTokens: v.NumSoftTokens, Positions: v.MMPosembSize,
		LayerNormEps: 1e-5, RMSNormEps: v.RMSNormEps,
		ImageToken: file.ImageTokenID, StartToken: file.BOITokenID, EndToken: file.EOITokenID,
	}, nil
}

// vision is the vision embedder's weights.  The matrices are BF16, as the
// checkpoints have them, on the accelerator; the position embeddings stay
// on the host, (Positions, 2, Width), [p][0] for column p and [p][1] for row
// p.
type vision struct {
	cfg                                *VisionConfig
	ln1w, ln1b, ln2w, ln2b, posw, posb *autograd.Value
	dense, denseB, proj, projB         *autograd.Value
	pos                                []float32
}

func (v *vision) values() []*autograd.Value {
	return []*autograd.Value{v.ln1w, v.ln1b, v.ln2w, v.ln2b, v.posw, v.posb, v.dense, v.denseB, v.proj, v.projB}
}

// visionReader reads a vision tensor as float32, with its shape.
type visionReader func(name string) ([]float32, []int, error)

// visionNames are the names of the embedder's tensors in a checkpoint:
// LayerNorms 1, 2 and that after the positions (weights and biases), the
// linear layer (weight and bias), the position embeddings, and the last
// linear layer.
type visionNames struct {
	ln1w, ln1b, ln2w, ln2b, posw, posb, dense, denseB, pos, proj string
}

var hfVisionNames = visionNames{
	ln1w: "model.vision_embedder.patch_ln1.weight", ln1b: "model.vision_embedder.patch_ln1.bias",
	ln2w: "model.vision_embedder.patch_ln2.weight", ln2b: "model.vision_embedder.patch_ln2.bias",
	posw: "model.vision_embedder.pos_norm.weight", posb: "model.vision_embedder.pos_norm.bias",
	dense: "model.vision_embedder.patch_dense.weight", denseB: "model.vision_embedder.patch_dense.bias",
	pos:  "model.vision_embedder.pos_embedding",
	proj: "model.embed_vision.embedding_projection.weight",
}

// The names in llama.cpp's projector files ("mmproj"), as Ollama has them.
var ggufVisionNames = visionNames{
	ln1w: "v.patch_norm.1.weight", ln1b: "v.patch_norm.1.bias",
	ln2w: "v.patch_norm.2.weight", ln2b: "v.patch_norm.2.bias",
	posw: "v.patch_norm.3.weight", posb: "v.patch_norm.3.bias",
	dense: "v.patch_embd.weight", denseB: "v.patch_embd.bias",
	pos:  "v.position_embd.weight",
	proj: "mm.input_projection.weight",
}

// loadVision reads the embedder's weights, in HF's layouts, and uploads
// them to acc.
func loadVision(acc toolbox.Accelerator, cfg *VisionConfig, width int, read visionReader, n visionNames) (*vision, error) {
	in := cfg.PatchSize * cfg.PatchSize * 3
	var err error
	get := func(name string, shape ...int) []float32 {
		if err != nil {
			return nil
		}
		var v []float32
		var got []int
		if v, got, err = read(name); err == nil && !slices.Equal(got, shape) {
			err = fmt.Errorf("tensor %q has shape %v, want %v", name, got, shape)
		}
		return v
	}
	vec := func(name string, size int) *autograd.Value {
		v := get(name, size)
		if v == nil {
			return nil
		}
		return autograd.Concrete(&array.AF32{Shape: []int{size}, V: v})
	}
	mat := func(name string, out, in int) *autograd.Value {
		v := get(name, out, in)
		if v == nil {
			return nil
		}
		bits := make([]uint16, len(v))
		array.F32ToBF16(bits, v)
		return autograd.Concrete16(tensor.BF16, bits, out, in)
	}
	v := &vision{
		cfg:  cfg,
		ln1w: vec(n.ln1w, in), ln1b: vec(n.ln1b, in),
		ln2w: vec(n.ln2w, width), ln2b: vec(n.ln2b, width),
		posw: vec(n.posw, width), posb: vec(n.posb, width),
		dense: mat(n.dense, width, in), denseB: vec(n.denseB, width),
		proj:  mat(n.proj, width, width),
		projB: autograd.Concrete(array.MakeAF32(width)),
	}
	v.pos = get(n.pos, cfg.Positions, 2, width)
	if err != nil {
		return nil, fmt.Errorf("vision embedder: %w", err)
	}
	vs := v.values()
	if err := autograd.AllocateValues(acc, vs); err != nil {
		autograd.Release(vs...)
		return nil, fmt.Errorf("while uploading the vision embedder: %w", err)
	}
	for _, x := range vs {
		if err := x.DropInit(); err != nil {
			return nil, err
		}
	}
	return v, nil
}

// ggufVision reads a Gemma 4 vision projector from a GGUF file, as
// llama.cpp converts them and Ollama stores them, for a model whose
// tokenizer has tokens.
func ggufVision(acc toolbox.Accelerator, path string, width int, tokens []string) (*vision, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if t, _ := f.String("clip.vision.projector_type"); t != "gemma4uv" {
		return nil, fmt.Errorf("%s: projector type %q isn't supported; gemma4uv is", path, t)
	}
	cfg := &VisionConfig{MaxTokens: 280, LayerNormEps: 1e-5, RMSNormEps: 1e-6}
	if eps, ok := f.Float("clip.vision.attention.layer_norm_epsilon"); ok {
		cfg.RMSNormEps = float32(eps)
	}
	// The patch size and number of positions are only in the tensors'
	// shapes.
	if t, ok := f.Tensors[ggufVisionNames.dense]; ok && len(t.Dims) == 2 {
		cfg.PatchSize = int(math.Round(math.Sqrt(float64(t.Dims[0] / 3))))
	}
	if t, ok := f.Tensors[ggufVisionNames.pos]; ok && len(t.Dims) == 3 {
		cfg.Positions = t.Dims[1]
	}
	for _, tok := range []struct {
		name string
		id   *int
	}{{"<|image|>", &cfg.ImageToken}, {"<|image>", &cfg.StartToken}, {"<image|>", &cfg.EndToken}} {
		if *tok.id = slices.Index(tokens, tok.name); *tok.id < 0 {
			return nil, fmt.Errorf("the tokenizer has no %s", tok.name)
		}
	}
	// llama.cpp's layouts differ from HF's: the position embeddings are
	// (2, Positions, Width), not (Positions, 2, Width), and a patch's
	// pixels are channel by channel, not pixel by pixel, in the first
	// LayerNorm and linear layer.
	read := func(name string) ([]float32, []int, error) {
		v, info, err := f.ReadF32(name)
		if err != nil {
			return nil, nil, err
		}
		shape := info.Shape()
		n := ggufVisionNames
		switch name {
		case n.pos:
			if len(shape) != 3 || shape[0] != 2 {
				return nil, nil, fmt.Errorf("tensor %q has shape %v", name, shape)
			}
			positions, width := shape[1], shape[2]
			out := make([]float32, len(v))
			for a := range 2 {
				for i := range positions {
					copy(out[(i*2+a)*width:(i*2+a+1)*width], v[(a*positions+i)*width:])
				}
			}
			return out, []int{positions, 2, width}, nil
		case n.ln1w, n.ln1b, n.dense:
			d := shape[len(shape)-1]
			pixels := d / 3
			out := make([]float32, len(v))
			for r := 0; r < len(v); r += d {
				for j := range d {
					out[r+j] = v[r+(j%3)*pixels+j/3]
				}
			}
			return out, shape, nil
		}
		return v, shape, nil
	}
	v, err := loadVision(acc, cfg, width, read, ggufVisionNames)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return v, nil
}

// Image is an image as Gemma 4 sees it: squares of PatchSize pixels, Rows
// by Cols of them, each a token.  It's an llm.PreparedImage.
type Image struct {
	Rows, Cols int
	// Patches are the squares' pixels, (Rows·Cols, PatchSize²·3): the
	// squares left to right, then top to bottom, and each square's pixels
	// likewise, as red, green and blue from 0 to 1.
	Patches *array.AF32
	tokens  []int
}

// Tokens returns the tokens that stand for the image in the context.
func (img *Image) Tokens() []int { return img.tokens }

// PrepareImage reads an image file (PNG, JPEG or GIF) and prepares it for
// AppendImages, as Gemma's image processor does: it's scaled, keeping its
// shape, to the most squares of PatchSize pixels that MaxTokens allows.
func (m *Model) PrepareImage(file llm.Image) (llm.PreparedImage, error) {
	if m.vision == nil {
		return nil, fmt.Errorf("gemma4: the model can't see images")
	}
	src, _, err := image.Decode(bytes.NewReader(file))
	if err != nil {
		return nil, fmt.Errorf("gemma4: %w", err)
	}
	return prepareImage(m.vision.cfg, src)
}

func prepareImage(cfg *VisionConfig, src image.Image) (*Image, error) {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if w == 0 || h == 0 {
		return nil, fmt.Errorf("gemma4: the image is empty")
	}
	rows, cols := imageSize(h, w, cfg.PatchSize, cfg.MaxTokens)
	if rows > cfg.Positions || cols > cfg.Positions {
		return nil, fmt.Errorf("gemma4: a %dx%d image is too narrow", w, h)
	}
	// The pixels, as RGB bytes, without alpha, as PIL's convert("RGB")
	// drops it.
	px := make([]uint8, 3*w*h)
	for y := range h {
		for x := range w {
			c := color.NRGBAModel.Convert(src.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			i := 3 * (y*w + x)
			px[i], px[i+1], px[i+2] = c.R, c.G, c.B
		}
	}
	p := cfg.PatchSize
	W, H := cols*p, rows*p
	px = resize(px, w, h, W, H)
	img := &Image{Rows: rows, Cols: cols, Patches: array.MakeAF32(rows*cols, p*p*3)}
	d := p * p * 3
	for r := range rows {
		for c := range cols {
			out := img.Patches.V[(r*cols+c)*d:]
			for y := range p {
				row := px[3*((r*p+y)*W+c*p):]
				for i := range 3 * p {
					out[y*3*p+i] = float32(row[i]) / 255
				}
			}
		}
	}
	img.tokens = make([]int, rows*cols+2)
	img.tokens[0], img.tokens[len(img.tokens)-1] = cfg.StartToken, cfg.EndToken
	for i := 1; i <= rows*cols; i++ {
		img.tokens[i] = cfg.ImageToken
	}
	return img, nil
}

// imageSize returns the rows and columns of squares of side p that an image
// of h by w pixels is scaled to: the most whose area is at most max
// squares, of about the image's shape, as Gemma's image processor chooses
// them (get_aspect_ratio_preserving_size).
func imageSize(h, w, p, max int) (rows, cols int) {
	factor := math.Sqrt(float64(max*p*p) / float64(h*w))
	rows = int(math.Floor(factor * float64(h) / float64(p)))
	cols = int(math.Floor(factor * float64(w) / float64(p)))
	switch {
	case rows == 0 && cols == 0:
		rows, cols = 1, 1
	case rows == 0:
		rows, cols = 1, min(w/h, max)
	case cols == 0:
		rows, cols = min(h/w, max), 1
	}
	return rows, cols
}

// resize scales an image of w by h RGB pixels to W by H, with an
// antialiased bicubic filter, as PIL and torchvision do: horizontally, then
// vertically, rounding to bytes after each.
func resize(px []uint8, w, h, W, H int) []uint8 {
	if w == W && h == H {
		return px
	}
	// Each output pixel's first input pixel, and the weights of it and
	// those after it.
	type kernel struct {
		start   int
		weights []float64
	}
	kernels := func(in, out int) []kernel {
		scale := float64(in) / float64(out)
		ss := max(scale, 1)
		support := 2 * ss // the cubic's support is 2
		ks := make([]kernel, out)
		for x := range ks {
			center := (float64(x) + 0.5) * scale
			lo := max(int(center-support+0.5), 0)
			hi := min(int(center+support+0.5), in)
			k := kernel{start: lo, weights: make([]float64, hi-lo)}
			var sum float64
			for i := range k.weights {
				k.weights[i] = cubic((float64(lo+i) - center + 0.5) / ss)
				sum += k.weights[i]
			}
			for i := range k.weights {
				k.weights[i] /= sum
			}
			ks[x] = k
		}
		return ks
	}
	round := func(v float64) uint8 {
		return uint8(math.Max(0, math.Min(255, math.Floor(v+0.5))))
	}
	// Horizontally.
	mid := make([]uint8, 3*W*h)
	for x, k := range kernels(w, W) {
		for y := range h {
			for c := range 3 {
				var s float64
				for i, wt := range k.weights {
					s += wt * float64(px[3*(y*w+k.start+i)+c])
				}
				mid[3*(y*W+x)+c] = round(s)
			}
		}
	}
	// Vertically.
	out := make([]uint8, 3*W*H)
	for y, k := range kernels(h, H) {
		for x := range W {
			for c := range 3 {
				var s float64
				for i, wt := range k.weights {
					s += wt * float64(mid[3*((k.start+i)*W+x)+c])
				}
				out[3*(y*W+x)+c] = round(s)
			}
		}
	}
	return out
}

// cubic is the bicubic filter of PIL and torchvision, with a = -0.5.
func cubic(x float64) float64 {
	const a = -0.5
	x = math.Abs(x)
	switch {
	case x < 1:
		return ((a+2)*x-(a+3))*x*x + 1
	case x < 2:
		return (((x-5)*x+8)*x - 4) * a
	}
	return 0
}

// embedImage computes the embeddings of an image's tokens, (Rows·Cols,
// Width), on the accelerator.
func (m *Model) embedImage(img *Image) (*array.AF32, error) {
	v, cfg := m.vision, m.vision.cfg
	if img.Rows > cfg.Positions || img.Cols > cfg.Positions {
		return nil, fmt.Errorf("gemma4: an image of %dx%d tokens is too large", img.Cols, img.Rows)
	}
	n, width := img.Rows*img.Cols, m.Config.Width
	pos := array.MakeAF32(n, width)
	for r := range img.Rows {
		for c := range img.Cols {
			out := pos.V[(r*img.Cols+c)*width : (r*img.Cols+c+1)*width]
			col, row := v.pos[(2*c)*width:], v.pos[(2*r+1)*width:]
			for i := range out {
				out[i] = col[i] + row[i]
			}
		}
	}
	x, p := autograd.Concrete(img.Patches), autograd.Concrete(pos)
	h := autograd.LayerNorm(x, v.ln1w, v.ln1b, cfg.LayerNormEps)
	h = autograd.LayerNorm(autograd.Linear(h, v.dense, v.denseB), v.ln2w, v.ln2b, cfg.LayerNormEps)
	h = autograd.LayerNorm(autograd.Add(h, p), v.posw, v.posb, cfg.LayerNormEps)
	h = autograd.Linear(autograd.Normalize(h, cfg.RMSNormEps, false), v.proj, v.projB)
	defer autograd.Release(x, p, h)
	if err := autograd.Infer(m.acc, []*autograd.Value{h}); err != nil {
		return nil, err
	}
	out := array.MakeAF32(n, width)
	if err := h.Get(out); err != nil {
		return nil, err
	}
	return out, nil
}
