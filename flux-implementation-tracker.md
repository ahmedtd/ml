# Image models in Go: open items

`cmd/flux-generate` generates images with Flux-dev and its finetunes, and
applies LoRAs. Each stage is tested against ComfyUI. A 20-step 1024×1024 image
takes 55 s on an RTX 5080; ComfyUI takes about 30 s.

`cmd/zimage-generate` does the same for Z-Image-Turbo, without LoRAs. It hasn't
been run with the real weights yet; see below.

This file lists only what's left. The plan, design notes, measurements and
session log are in its history: `git show a3b366f:flux-implementation-tracker.md`.

## Z-Image-Turbo

The tokenizer matches Hugging Face's. The text encoder (`models/qwen3`), and the
transformer and sampler (`models/zimage`), match ComfyUI on tiny random models,
whose references are committed. With zeros for weights, a 1024×1024 step takes
1.5 s on the RTX 5080.

- **To do: check the real weights.** It needs `z_image_turbo_bf16.safetensors`
  and `qwen_3_4b.safetensors`. Then run `python/gen_zimage_golden.py text`,
  then `dit`, then the tests in `models/qwen3` and `models/zimage`, and look at
  some images. The `text` and `dit` subcommands haven't been run either.
- Not implemented: LoRAs, guidance and negative prompts (which the undistilled
  Z-Image needs), and editing.

## wgpu changes to upstream

These are on the `cooperative-matrix` branch of `../go-wgpu`, based on
gogpu/wgpu v0.35.5 and used through the gitignored `go.work`. The branch
hasn't been pushed anywhere. On 2026-12-08, none of it was upstream (f90b81e),
and only a05339f applied there without conflicts.

Suggested pull requests, simplest first:

| Commits | Change | Without it |
|---|---|---|
| caad815 | Report the smallest of the x, y and z workgroup limits, not just x | No effect here: `wgpuops` caps the limit at 65535. Other programs' large dispatches silently run only in part |
| c1f988d | Report the device's real maximum buffer size | Tensors are limited to 256 MiB, too small for 1024×1024 |
| a05339f | Widen barriers after copies, to avoid stale reads with NVIDIA's driver (595.99) | No effect here: `wgpuops/transfer.go` works around it |
| 7dee46b | Add `Adapter.AvailableDeviceMemory` | Every DiT block is uploaded again at each step |
| d5218d7, 7611822, 41b458a | Cooperative matrices for SPIR-V shaders, and `Adapter.CooperativeMatrixProperties` | Everything runs in fp32: 24 s per step when last measured, not 2.2 s |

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

- **LoRAs haven't been tried with a real file**, only made-up ones. DoRA, LoHa,
  LoKr, and changes to T5, biases or norms are rejected with an error.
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
- A rank 4 LoRA on nearly every block layer adds 0.6 s per step. That hasn't
  been profiled.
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
`python/gen_text_encoder_golden.py`, `python/gen_flux_golden.py` and
`python/gen_zimage_golden.py`. Run those with `~/project/ComfyUI/venv/bin/python -I`.

- **To do:** one command that fetches or generates everything the tests need, so
  that they don't depend on a local ComfyUI install.
