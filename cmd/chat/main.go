// Command chat chats with a language model on the GPU, printing its replies
// as they're generated.
//
//	go run ./cmd/chat -model Qwen/Qwen3-4B -prompt "Why is the sky blue?"
//
// With -prompt, it answers that and exits; otherwise it reads messages from
// the terminal, a line each, until end of input.  /reset starts a new chat.
//
// -model is a model's directory as Hugging Face has it, with config.json,
// generation_config.json, tokenizer.json and its safetensors, or the name of
// one in the Hugging Face cache, as "hf download" puts it (which may be
// written hf:org/name).  It can also be ollama: and the name of a model that
// "ollama pull" has fetched, such as ollama:gemma4:12b;
// that model chats as it does in Ollama, with its Modelfile's system prompt,
// stop strings and sampling, and Ollama's choice of chat template.  These are
// supported:
//
//   - Qwen3 (such as Qwen/Qwen3-4B, which needs about 9 GB of GPU memory, and
//     288 KiB more for each token of the chat)
//   - Gemma 4 (google/gemma-4-12B-it, which needs about 13 GB, and 32 KiB more
//     for each token), also from Ollama, quantized as F16, BF16, Q8_0, Q4_K
//     or Q6_K: it's dequantized as it's loaded, so it needs as much memory as
//     google/gemma-4-12B-it does
//
// The models can think before they answer; -think turns that on.  The
// defaults of -temperature, -top-k and -top-p are the model's
// recommendations.  -temperature 0 always picks the most likely token.
//
// -accelerator picks where it runs; by default, Vulkan if it works, then
// WebGPU, then the CPU.  On Vulkan, with a GPU that has tensor cores, prompts
// of 16 tokens or more multiply matrices in bf16, which is faster; -fp32
// turns that off.  Generating the reply is float32 either way.
//
// As the models' chat templates do, the reasoning is dropped from the chat
// once the reply is complete, so later turns see only the answers.
package main

import (
	"context"
	"flag"
	"fmt"
	"github.com/ahmedtd/ml/cmd/internal/accel"
	"log"
	"math/rand/v2"
	"os"
	"time"

	"github.com/ahmedtd/ml/cmd/internal/chatcli"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/llm/auto"
)

var (
	model       = flag.String("model", "Qwen/Qwen3-4B", "the model's directory, its name in the Hugging Face cache, or ollama: and its name in Ollama")
	prompt      = flag.String("prompt", "", "a message to answer, then exit; if empty, chat in the terminal")
	system      = flag.String("system", "", "a system prompt")
	think       = flag.Bool("think", false, "let the model reason before it answers")
	temperature = flag.Float64("temperature", -1, "sampling temperature; 0 is greedy (default: the model's recommendation)")
	topK        = flag.Int("top-k", -1, "sample from only the K most likely tokens; 0 is all (default: the model's recommendation)")
	topP        = flag.Float64("top-p", -1, "sample from only the most likely tokens with this much probability (default: the model's recommendation)")
	seed        = flag.Uint64("seed", 0, "sampling seed (0: random)")
	maxTokens   = flag.Int("max-tokens", 4096, "the most tokens in a reply")
	maxContext  = flag.Int("context", 8192, "the most tokens in the chat")
	stats       = flag.Bool("stats", true, "print the speed after each reply")
	accelerator = accel.Flag(nil)
	fp32        = flag.Bool("fp32", false, "run prompts in fp32 even if the GPU has fast bf16 hardware (slower)")
	images      []llm.Image
)

func main() {
	flag.Func("image", "an image file to send with the first message; may be repeated", func(name string) error {
		data, err := os.ReadFile(name)
		images = append(images, data)
		return err
	})
	flag.Parse()
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	if *seed == 0 {
		*seed = rand.Uint64()
	}
	if *maxTokens < 1 || *maxContext < 1 {
		return fmt.Errorf("-max-tokens and -context must be at least 1")
	}

	acc, closeAcc, desc, err := accel.Open(*accelerator, log.Printf)
	if err != nil {
		return err
	}
	defer closeAcc()
	log.Printf("running on %s", desc)
	start := time.Now()
	m, err := auto.Load(acc, *model, auto.Options{MaxContext: *maxContext, FP32: *fp32})
	if err != nil {
		return fmt.Errorf("loading %s: %w", *model, err)
	}
	defer m.Close()

	sampler := m.Sampler(*think)
	if *temperature >= 0 {
		sampler.Temperature = *temperature
	}
	if *topK >= 0 {
		sampler.TopK = *topK
	}
	if *topP >= 0 {
		sampler.TopP = *topP
	}
	sampler.Rand = rand.New(rand.NewPCG(*seed, 0))
	penalty := ""
	if sampler.RepeatPenalty > 1 {
		penalty = fmt.Sprintf(", repeat penalty %g", sampler.RepeatPenalty)
	}
	log.Printf("loaded %s (%s) in %v; temperature %g, top-k %d, top-p %g%s, seed %d",
		m.Dir, m.Arch, time.Since(start).Round(time.Millisecond), sampler.Temperature, sampler.TopK, sampler.TopP, penalty, *seed)

	return chatcli.Run(context.Background(), m, *prompt, chatcli.Options{
		System:    *system,
		Think:     *think,
		Sampler:   sampler,
		MaxTokens: *maxTokens,
		Stats:     *stats,
		Images:    images,
	})
}
