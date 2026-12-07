package clip_test

import (
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/ahmedtd/ml/bpe"
	"github.com/ahmedtd/ml/models/clip"
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// This example encodes two prompts with CLIP-L and prints the start of each
// pooled vector, the 768-dimensional embedding that Flux conditions on.
//
// It needs clip_l.safetensors (for example, from ComfyUI's
// models/text_encoders directory), found here through ML_TEXT_ENCODERS_DIR.
// The example has no Output comment, so `go test` compiles it but doesn't
// run it.
func Example() {
	prompts := []string{
		"a photo of a cat",
		"A cyberpunk city at night, neon lights reflecting on rain-soaked streets",
	}

	// 1. Tokenize. EncodeContext gives each prompt the 77-token form CLIP
	// expects: start token, the prompt's tokens, end token, then padding.
	tok, err := bpe.NewCLIPTokenizer()
	if err != nil {
		log.Fatal(err)
	}
	var tokens [][]int
	for _, p := range prompts {
		tokens = append(tokens, tok.EncodeContext(p))
	}

	// 2. Load the weights. OpenSafeTensors reads only the file's header;
	// Load then reads each tensor, converting F16 to float32. The file must
	// stay open until Load returns.
	f, err := os.Open(filepath.Join(os.Getenv("ML_TEXT_ENCODERS_DIR"), "clip_l.safetensors"))
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	st, err := array.OpenSafeTensors(f)
	if err != nil {
		log.Fatal(err)
	}
	model, err := clip.Load(st, clip.CLIPL)
	if err != nil {
		log.Fatal(err)
	}

	// 3. Pick an accelerator: the GPU if there is one, else the CPU.
	var acc toolbox.Accelerator = simdops.Accelerator{}
	if gpu, err := wgpuops.NewAccelerator(nil); err == nil {
		defer gpu.Close()
		acc = gpu
	} else if !errors.Is(err, wgpuops.ErrNoAdapter) {
		log.Fatal(err)
	}

	// 4. Build the graph for this batch, feed it the tokens, and run it.
	// Infer computes just what's needed for the outputs you ask for (here,
	// the pooled output), recycling intermediate buffers as it goes. The
	// first run also uploads the weights to the accelerator. To encode
	// another batch of the same size, call SetTokens and Infer again.
	graph := model.Build(len(tokens), bpe.CLIPContextLength)
	outputs := []*autograd.Value{graph.Pooled}
	defer autograd.Free(outputs)
	if err := graph.SetTokens(acc, tokens); err != nil {
		log.Fatal(err)
	}
	if err := autograd.Infer(acc, outputs); err != nil {
		log.Fatal(err)
	}

	// 5. Read back the result, (batch, 768).
	pooled := array.MakeAF32(graph.Pooled.Shape...)
	if err := graph.Pooled.Get(pooled); err != nil {
		log.Fatal(err)
	}
	width := model.Config.Width
	for i, p := range prompts {
		fmt.Printf("%q: %.4f ...\n", p, pooled.V[i*width:i*width+4])
	}
}
