# Image models and LLMs in Go: open items

`cmd/image-generate` generates images with Flux-dev and its finetunes, and
applies LoRAs. Each stage is tested against ComfyUI. A 20-step 1024×1024 image
takes 55 s on an RTX 5080; ComfyUI takes about 30 s.

It does the same for Z-Image-Turbo, without LoRAs. An 8-step
1024×1024 image takes 23 s. It runs Z-Image (Tongyi-MAI/Z-Image, the
undistilled base) as ComfyUI's workflow does: the same transformer and
res_multistep sampler, 25 steps, shift 3, and CFG 4 against a negative prompt
(the empty prompt's encoding by default), each step running the model on both,
one after the other, as ComfyUI does when their lengths differ. A 1024×1024
image takes 83 s, 2.7 s a step, and peaks at 13 GB of GPU memory, as
Z-Image-Turbo does. Its tensors are Z-Image-Turbo's, so `auto.Arch` tells them
apart by the release's scheduler shift (6 for Z-Image, 3 for Turbo) or, for
ComfyUI's files, "turbo" in the name; `-arch` overrides it. Z-Image isn't yet
checked against ComfyUI step by step. Both are `diffusion.Generator`s
(`flux.NewGenerator`, `zimage.NewGenerator`); `diffusion/auto.Load` picks the
architecture from the checkpoint's tensor names, or a diffusers directory's
`model_index.json`.

`cmd/chat` chats with a model from its Hugging Face directory or the Hugging
Face cache (`-model Qwen/Qwen3-4B`, the default, or `google/gemma-4-12B-it`),
with or without thinking, sampling as the model's `generation_config.json`
recommends. `llm/auto.Load` picks the architecture from `config.json`'s
`model_type`; both read sharded checkpoints (`array.MapCheckpoint`).

- Qwen3: greedy generation matches HF transformers token for token, with
  logits within 5e-6 of the largest. Qwen3-4B writes about 54 tokens a
  second. The size comes from `config.json`; models with a separate
  `lm_head` (8B and up) aren't supported.
- Gemma 4 12B: its BF16 matrices are stored in F8_E4M3 with a scale per row,
  so that it fits in 16 GB. Against HF transformers given the same rounded
  weights, the first 6 layers agree to 3e-5, and the whole model (HF in bf16)
  to about 2% of the largest logit, with the same greedy tokens. It writes
  about 28 tokens a second, and reads prompts at about 107.

`cmd/chat -model ollama:gemma4:12b` runs a Gemma 4 that `ollama pull`
fetched (`models/ollama` finds its manifest and blobs; its draft model, for
speculative decoding, is ignored). It chats as it does in Ollama: the
Modelfile's system prompt, stop strings and sampling (with llama.cpp's repeat
penalty), and the chat template Ollama 0.40.16 picks. gemma4:12b uses Ollama's
built-in gemma4 renderer, which is Google's template, so `gemma4.RenderChat`
renders it, with thinking, tool calls and images (from its vision projector).
`toolbox/gguf` reads the GGUF; its Q4_K, Q6_K and Q8_0 matrices stay quantized
on the GPU, and the kernels decode them. The config comes from the GGUF's
metadata and equals HF's. The tokenizer comes from its vocab and matches HF's
on the golden texts. The first 6 layers' logits are within 0.98 cosine of
HF's. It loads in about 3 s (6 s with the vision projector) and writes about
27 tokens a second.

Both chat through `llm.Chatter` (`gemma4.NewChat`, `qwen3.NewChat`), which
takes a whole chat, as Ollama's API does, and sends the reply's reasoning and
answer on a channel as they're generated. `llm.ChatModel` keeps the last chat
in the model's context and runs only what a request adds to it. Left for
coxswain: tool definitions and tool calls in the chat templates and replies.

`cmd/image-generate` runs Tongyi-MAI/Z-Image-Turbo as Tongyi releases it
(diffusers' layout, from the Hugging Face cache), or ComfyUI's files. The
release's diffusion model is F32, which is BF16 values stored as F32: it
matches ComfyUI's z_image_turbo_bf16.safetensors exactly, and `stream` rounds
it to BF16 as it uploads it, which makes the first two steps take about 5 s.
Its separate to_q, to_k and to_v are three matrix multiplies rather than
ComfyUI's one qkv, which makes steps about 5% slower. Its VAE is
ae.safetensors rounded to BF16. Its text encoder, like ComfyUI's
qwen_3_4b.safetensors, is Qwen/Qwen3-4B with rows of the last layer's MLP
zeroed (59% of `up_proj`'s, 16% of `down_proj`'s); Z-Image doesn't use that
layer, but it's no good for chat.

It also runs MOSS-Image (OpenMOSS-Team/MOSS-Image-Base, `mossimage`) as the
release's diffusers pipeline does: Qwen3.5-9B's text model encodes the prompt
(`qwen35`, with its Gated DeltaNet layers), the 5B single-stream DiT samples
50 Euler steps at shift 5 with CFG 3 against the empty prompt, skipping block
22 in the negative pass, and FLUX.2's VAE decodes. The text encoder, DiT and
VAE each match the reference within 1e-5 relative. A 1024×1024 image takes
2m14s: 4.7 s to encode, 2.4 s a step (both passes), 3 s to decode.

This file lists only what's left. The plan, design notes, measurements and
session log are in its history: `git show a3b366f:flux-implementation-tracker.md`.

## Gaps in Z-Image support

- Not implemented: LoRAs, guidance and negative prompts (which the undistilled
  Z-Image needs), and editing.
- Scaled fp8 checkpoints are rejected, as for Flux.

## Gaps in MOSS-Image support

- Loads only the release directory (`hf download OpenMOSS-Team/MOSS-Image-Base`);
  there's no single-file or ComfyUI format.
- Not implemented: LoRAs, editing, and skipping layers in the positive pass
  (`-uncond-skip` only affects the negative one).
- The noise comes from Go's PCG, not torch's generator, so a seed doesn't
  reproduce the reference pipeline's image.
- The text encoder runs in fp32 and is reloaded every run. Its Gated DeltaNet
  is a sequential recurrence (`GatedDeltaRule`), not the chunked form, which
  is fine for prompts but would be slow for long contexts.

## Gaps in LLM support

- **Speed.** A token takes 16.7 ms after a short context, 19.2 ms after 900
  tokens and 28.3 ms after 3800 (`BenchmarkDecode`). Reading the weights takes
  about 9 ms, so most of the time is the CPU recording about 1300 dispatches,
  roughly 10 µs each in wgpu. Fusing ops (RMSNorm is two) would cut that.
  Longer contexts also copy the whole cache each step in `Concat`.
- **Prompts run at about 100 tokens a second**, in fp32. The bf16 cooperative
  matrix kernels (`SetBF16`) would be much faster, at some cost in accuracy,
  and the graph for each chunk is built anew.
- The key/value cache is fp32, 288 KiB a token. The context defaults to 8192
  tokens; Qwen3-4B supports 32K.
- Not implemented: tool calls, stop strings, repetition penalties, and other
  Qwen3 sizes (only the config is missing for the dense ones).

## Gaps in Gemma 4 support

- **Speed.** A token takes 34 to 37 ms (`BenchmarkDecode`, up to 3800 tokens of
  context); reading the 12 GB of weights takes about 13 ms. As for Qwen, most
  of the rest is recording about 2000 dispatches. Each matrix's row scale is a
  separate multiply (336 dispatches a token), which the fp8 kernels could
  apply themselves. Prompts run at about 107 tokens a second, limited by the
  tiled fp8 Dense kernel.
- **Short prompts have about 0.7 s of overhead**: each multi-token append
  builds a new graph, and allocates and frees all its tensors (each `Free`
  waits for the GPU).
- **Going back in the context can re-run all of it.** The sliding layers keep
  the window plus up to 256 positions, so `Truncate` to further back than that
  runs the whole context again (correctly, at prompt speed). `llm.ChatModel`
  goes back to the start of every reply, as the chat template drops reasoning
  and the empty thought from history, so a reply of more than about 256
  tokens re-runs the chat. Fix: keep the sliding caches' dropped chunks on the
  host while a truncation point is in their window, and restore them.
- **GPU memory is tight**: the 12B model takes about 12.4 GB with its caches,
  plus about 0.4 GB working memory, which fails if other programs hold more
  than about 2.5 GB. The key/value caches are fp32.
- Loading takes 22 to 28 s, mostly converting to fp8 on the CPU
  (`F32ToF8E4M3` uses `math.Frexp`; bit manipulation would be much faster).
  Caching the converted weights on disk would avoid it.
- Not implemented: images, audio and video (the vision and audio towers are
  in the checkpoint), tool calls, and the other Gemma 4 models: E2B and E4B
  (per-layer embeddings, keys and values shared across layers), 26B-A4B
  (mixture of experts). The 31B dense model might work as is, but its fp8
  weights wouldn't fit in 16 GB.
- GGUF weights are dequantized as they load, not kept quantized: the 12B model
  could take about 7.4 GB with Q4_K kernels on the GPU, rather than 13 GB.
- Ollama differences: a chat that ends with an assistant message isn't
  continued as a prefix, as Ollama does with Jinja templates. Templates older
  than `.Messages`, Ollama's built-in renderers, stop strings that aren't one
  token, and min_p, mirostat and the other samplers aren't supported.
  `num_ctx` is ignored in favour of `-context`.

## wgpu changes to upstream

These are on the `cooperative-matrix` branch of `../go-wgpu`, based on
gogpu/wgpu v0.35.5, and `buffer-scope-indices` adds one more on top of it.
That's the branch checked out, used through the gitignored `go.work`. Neither
branch has been pushed anywhere. On 2026-12-08, none of it was upstream
(f90b81e), and only a05339f applied there without conflicts.

Suggested pull requests, simplest first:

| Commits | Change | Without it |
|---|---|---|
| caad815 | Report the smallest of the x, y and z workgroup limits, not just x | No effect here: `wgpuops` caps the limit at 65535. Other programs' large dispatches silently run only in part |
| c1f988d | Report the device's real maximum buffer size | Tensors are limited to 256 MiB, too small for 1024×1024 |
| a05339f | Widen barriers after copies, to avoid stale reads with NVIDIA's driver (595.99) | No effect here: `wgpuops/transfer.go` works around it |
| 7dee46b | Add `Adapter.AvailableDeviceMemory` | Every DiT block is uploaded again at each step |
| d5218d7, 7611822, 41b458a | Cooperative matrices for SPIR-V shaders, and `Adapter.CooperativeMatrixProperties` | Everything runs in fp32: 24 s per step when last measured, not 2.2 s |
| e5296da (`buffer-scope-indices`) | Clear and walk a buffer usage scope by the indices it uses, not up to the highest index | Recording a dispatch takes time in proportion to the number of live buffers: Qwen3 steps 16.6 ms instead of 17.3 |

caad815 adds to a test file that c1f988d creates, so move that test if it goes
first. Once a release has all of these, drop the `go.work`. The workarounds in
`wgpuops` can then go too.

Possible further work upstream:

- **Cooperative matrices in WGSL**, to replace our precompiled SPIR-V. Rust wgpu
  has an [experimental extension](https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices/index.html).
  gogpu/naga accepts its `enable` line, but not the `coop_mat` types
  (`PARITY-UPSTREAM-001`). The extension's documentation shows only f16 and f32
  matrices. We need bf16: Flux's activations reach 226,000, and f16 stops at
  65,504.
- **`Buffer.Map` waits for the whole GPU to go idle** (v0.35.5). Uploads reach
  6–7 GB/s, though the GPU's copies alone reach 25. Reusing staging buffers in a
  ring didn't make steps faster.

## Gaps in Flux support

- **Some LoRAs are rejected with an error:** DoRA, LoHa, LoKr, and those that
  change T5, biases or norms. One real LoRA has been checked against ComfyUI
  (`2000analogcore_v3`, kohya names, rank 16).
- **Scaled fp8 checkpoints** (such as `flux1-krea-dev_fp8_scaled`) are rejected.
- **T5-XXL needs about 10 GB of free VRAM.** Streaming its blocks, as the DiT
  does, would fix that.
- **ComfyUI's seeds aren't reproduced**, so full images can't be compared with
  its output. That needs PyTorch's CPU `randn`.
- Not implemented: batches, Flux-schnell, and image-to-image (which needs the
  VAE encoder).

## LoRA finetuning

Not started. It needs:

- the VAE encoder
- a cache of encoded captions
- trainable LoRA weights (the inference code already runs them beside the
  frozen weights)
- gradients through streamed weights
- activation checkpointing
- attention with gradients that's fast enough: `FusedAttention` is
  inference-only, and `HeadAttention` is slower

## Speed

A 1024×1024 step takes 2.2 s. Timing each kernel alone: Dense 0.75 s, attention
0.69 s (0.22 of it softmax), slices 0.17 s, everything else about 0.4 s. About
17 of the 57 blocks are also uploaded at each step, partly overlapping that.

- Split q, k and v without copying them, then speed up softmax and uploads.
- A LoRA on nearly every block layer adds 0.6 s per step at rank 4, and 0.7 s at
  rank 16. That hasn't been profiled.
- `simdops` (the CPU backend) is single-threaded, so it's only practical for
  tests.

## Tests

The model tests skip unless these are set:

```
ML_FLUX_DIR=~/project/ComfyUI/models \
ML_TEXT_ENCODERS_DIR=~/project/ComfyUI/models/text_encoders \
go test -p 1 -timeout 60m ./...
```

They also need reference outputs in `testdata/golden` (gitignored), written by
`python/gen_text_encoder_golden.py`, `python/gen_flux_golden.py`,
`python/gen_zimage_golden.py`, `python/gen_qwen3_golden.py chat` and
`python/gen_gemma4_golden.py layers` and `chat`. Run those with
`~/project/ComfyUI/venv/bin/python -I`. The Gemma 4 tests find the model in
the Hugging Face cache, or `$ML_GEMMA4_DIR`; `chat` needs about 30 GB of RAM.
The Qwen3 tests find Qwen/Qwen3-4B there too, or in `$ML_QWEN3_DIR`.

The MOSS-Image and Qwen3.5 tests find OpenMOSS-Team/MOSS-Image-Base in the
Hugging Face cache, or in `$ML_MOSS_DIR`. Their goldens come from
`python/gen_mossimage_golden.py text`, `dit` and `vae` (`tokens` and `tiny`
write the committed small ones). That script needs diffusers, which the
ComfyUI venv lacks: make a venv from ComfyUI's python, add a `.pth` file
pointing at the ComfyUI venv's site-packages, and
`pip install 'huggingface-hub<2' 'diffusers<0.40'` (a newer huggingface-hub
breaks transformers).

- **To do:** one command that fetches or generates everything the tests need, so
  that they don't depend on a local ComfyUI install.
