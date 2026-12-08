# Flux in Go: implementation tracker

Branch: `clip-impl` (text encoders); start a new branch for Part 2. This is
a multi-session effort. Update the checkboxes and the session log at the end
of each session.

## Goal

Generate images with Flux-dev end to end in Go, on top of `toolbox/autograd`,
matching ComfyUI's default Flux workflow numerically. Then, later, finetune
it (LoRA). Every stage is checked against a PyTorch/ComfyUI reference.

The pipeline, and where each piece stands:

| Stage | What it does | Status |
|---|---|---|
| Text conditioning | prompt → CLIP-L pooled `vec [768]` + T5-XXL `txt [T≥256, 4096]` | **Done** (Part 1, `flux.TextEncoders`) |
| Noise + packing | seed → latent noise `[16, H/8, W/8]` → 2×2 patches `[(H/16)(W/16), 64]`, plus position ids | Phase 11 |
| Sampler | ~20 Euler steps over a shifted flow-matching schedule, one DiT forward per step | Phase 11 |
| DiT | Flux transformer: 19 double-stream + 38 single-stream blocks, 11.9B params | Phases 7–9 |
| VAE decode | unpacked latent → RGB `[3, H, W]` | Phase 10 |
| Output | RGB → PNG, and a `go run` command tying it together | Phase 12 |

What makes Part 2 harder than Part 1 is size: the DiT doesn't fit in VRAM at
16 bits, and at 1024×1024 several activations exceed the device's buffer
limits (see "Constraints" in Part 2).

Ops stay generic where possible, since Gemma is the other long-term target.

# Part 1: Text encoders (CLIP-L + T5-XXL) — DONE

Run the two text encoders that Flux conditions on, matching PyTorch:

- **CLIP-L** (`clip_l.safetensors`) → pooled vector `[B, 768]`. This is the
  EOS-token hidden state after the final LayerNorm, with no `text_projection`.
  It feeds Flux's `vector_in`.
- **T5-XXL encoder** (`t5xxl_fp16.safetensors`) → token sequence
  `[B, ≥256, 4096]`. It feeds Flux's `txt_in`.

Non-goals: training or finetuning the encoders. Flux keeps both frozen, and
finetuning can cache their outputs. The ops still have backprop, for Gemma
and for LoRA.

## Reference material

- Weights: `~/project/ComfyUI/models/text_encoders/{clip_l,t5xxl_fp16}.safetensors`
  (both F16).
- ComfyUI reference implementations:
  - `comfy/clip_model.py`: CLIP text transformer. Causal mask at line ~174;
    pooled output via EOS argmax at line ~189.
  - `comfy/sd1_clip.py`: `SDClipModel` wrapper (layer selection, padding).
  - `comfy/text_encoders/t5.py`: T5 encoder.
  - `comfy/text_encoders/flux.py`: `FluxClipModel` and `FluxTokenizer`. Shows
    which outputs Flux keeps.
  - `comfy/ldm/flux/model.py`: how Flux consumes them (`txt_in`, `vector_in`,
    `guidance_in`).
- Tokenizer data:
  - CLIP: `~/project/ComfyUI/comfy/sd1_tokenizer/{vocab.json,merges.txt}`
  - T5: `~/project/ComfyUI/comfy/text_encoders/t5_tokenizer/tokenizer.json`
- Python with torch/transformers/safetensors: `~/project/ComfyUI/venv`. Use it
  to generate golden outputs; don't add torch to `python/venv`.

### CLIP-L text model (openai/clip-vit-large-patch14)

| | |
|---|---|
| vocab | 49408 (BOS 49406, EOS 49407, pad = EOS for SD/Flux usage) |
| context | 77 tokens, learned absolute position embedding `[77, 768]` |
| layers / width / heads | 12 / 768 / 12 (head dim 64) |
| MLP | 768 → 3072 → 768, `quick_gelu(x) = x·sigmoid(1.702x)` |
| norm | pre-LN LayerNorm (eps 1e-5) with bias; `final_layer_norm` at the end |
| attention | **causal mask**, scaled by 1/√64, q/k/v/out projections all have bias |
| pooled | `final_layer_norm(x)[b, index of first EOS token]` |

Tensor names look like `text_model.encoder.layers.N.{layer_norm1,self_attn.{q,k,v,out}_proj,layer_norm2,mlp.fc1,mlp.fc2}`,
plus `text_model.embeddings.*` and `text_model.final_layer_norm`. 196 tensors,
123M params.

### T5 v1.1 XXL encoder

| | |
|---|---|
| vocab | 32128, SentencePiece/Unigram; EOS `</s>` = 1, pad = 0, no BOS |
| layers / width / heads | 24 / 4096 / 64 (head dim 64) |
| FFN | gated GELU: `wo(gelu_tanh(wi_0 x) * wi_1 x)`, inner 10240, no biases |
| norm | RMSNorm (no mean subtraction, no bias), eps 1e-6, pre-norm; `final_layer_norm` at the end |
| attention | bidirectional plus padding mask, **no 1/√d scaling**, no biases |
| positions | no position embeddings. Relative position bias, 32 buckets, max distance 128, bidirectional bucketing. Stored only in block 0 (`relative_attention_bias.weight [32, 64]`) and shared by all layers |

220 tensors, 4.9B params, about 9.8 GB in F16 and about 19.6 GB as F32.

## Phase 0: Infrastructure
- [x] safetensors reader: `array.OpenSafeTensors` in `toolbox/array/safetensors.go`.
      Parses only the header; `ReadAF32(name)` loads one tensor on demand
      (F32/F16/BF16 → fp32, any rank); `ReadBytes` gives raw stored bytes
      for the later fp16 storage path. Replaced the old F32-only, rank ≤3,
      read-everything `ReadSafeTensors`, which had no callers and would have
      failed on both checkpoints.
- [x] fp16 → fp32 conversion (`F16ToF32` via a 64K lookup table,
      `BF16ToF32`), with an exhaustive test over all 65536 f16 bit patterns
      and a fixture written by the Python safetensors library
      (`python/gen_safetensors_testdata.py` → `toolbox/array/testdata/`).
- [x] Golden-output script: `python/gen_text_encoder_golden.py`
      `{tokens,clip,t5}`, run with `~/project/ComfyUI/venv/bin/python -I`.
      - `tokens` writes token ids for 18 tricky prompts (whitespace, NFC/NFD,
        CJK, emoji, Greek, Turkish İ, special-token text, overlong) from the HF
        tokenizers ComfyUI uses: `bpe/testdata/clip_tokens.json` and
        `sentencepiece/testdata/t5_tokens.json` (committed).
      - `clip` writes `testdata/golden/clip_l.safetensors` (gitignored, 10 MB):
        `input_ids` (I32 `[3,77]`), `hidden_states.{0..12}` (0 = embeddings,
        i = output of layer i-1, all before the final LN), `last_hidden_state`,
        `pooled`, for 3 prompts (the third is empty). Built as ComfyUI does for
        Flux. HF's output was cross-checked against ComfyUI's own
        `comfy/clip_model.py`: max diff 5e-6.
      - `t5` writes `testdata/golden/t5xxl.safetensors` (gitignored, 42 MB):
        `input_ids` (I32 `[2,256]`), `hidden_states.{0,1,2,23}` (input to that
        block), `last_hidden_state` (after the final norm), for the first 2
        prompts. 21 s and 30 GB peak RAM on CPU.
      - Prompts are stored as JSON in the safetensors metadata key `prompts`.
      - transformers 5 quirk: `CLIPTextModel` keys no longer have the
        `text_model.` prefix; the script strips it when loading.
- [x] Test gating for the large weight files: tests needing them read
      `ML_TEXT_ENCODERS_DIR` and skip when it is unset. Run with
      `ML_TEXT_ENCODERS_DIR=~/project/ComfyUI/models/text_encoders go test ./...`.

## Phase 1: Ops needed by both encoders (and Gemma)

**Design (2026-12-05).** Keep the op set small and generic; fuse later only if
profiling says so.

- **Broadcasting is trailing-suffix only.** For `Add`/`Mul`, operand `b` must
  have a shape equal to a trailing part of `a`'s shape (numpy rules, minus
  size-1 dims). That covers biases `[D]` over `[B,T,D]`, CLIP's causal mask
  `[T,T]` and T5's relative bias `[H,T,T]` over scores `[B,H,T,T]`. Flux runs
  both encoders with **no padding mask** (ComfyUI: `sd3_clip.py` T5
  `attention_mask=False`; CLIP `enable_attention_masks=False`), so no
  `[B,1,1,T]` broadcast is needed. The gradient for a broadcast operand
  sums over the leading dims: that's `BackpropDjdb`, generalized from
  "last dim" to "any suffix".
- **Masks** are finite large negatives (-1e30), not -inf, since WGSL may
  assume no infinities.
- **Norms without affine.** `Normalize(x, y, eps, center)` does LayerNorm
  (`center`) or RMSNorm (`!center`) over the last axis. The weight and bias
  are applied with broadcast `Mul`/`Add`. The backward pass recomputes the
  statistics from x, so nothing extra is stored. Gemma's `(1+w)` RMSNorm is
  handled by adjusting the weights at load time.
- **Dense** accepts x of shape `(..., in)` (leading dims flattened into batch).
  T5's bias-less linears pass a zero, non-trainable bias.
- **MatMul** is batched `[..., M, K] x [..., K, N]` with `TransA`/`TransB`,
  an `Alpha` scale (folds in 1/√d) and `Accumulate`. Batch dims must match
  exactly (no broadcasting). The backward pass is expressed as more MatMuls.
- **Permute** of arbitrary axes (rank ≤ 8), with `accumulate` for the
  backward pass (inverse permutation).
- **Gather** (CLIP EOS pooling) is not a new op: reshape hidden states to
  `[B*T, D]` and use `EmbeddingFrom` with host-computed row indices
  `b*T + eosPos`.
- **Activations** go behind an enum (`act.GELUTanh`, `act.QuickGELU`, `act.SiLU`)
  with one forward and one backward op. SiLU is included now because Flux
  needs it, and it costs three lines.
- New shared shape and parameter logic lives in `toolbox/matmul` and `toolbox/act`,
  following the existing `toolbox/conv` pattern.

Each op has: an `Accelerator` method on simdops and wgpuops, checked
against a float64 reference on both (`toolbox/transformer_test.go`), and an
autograd node, gradient-checked against finite differences
(`toolbox/autograd/transformer_test.go`).

- [x] Elementwise `Mul` with broadcast, plus `MulAddInto`/`MulSumInto` for its
      gradients; `Add` now broadcasts; `BackpropDjdb` sums to any suffix
- [x] Batched `MatMul` with `TransA`/`TransB`/`Scale`/`Accumulate`
      (`toolbox/matmul`); its backward pass is four more MatMul cases
- [x] `Permute` (rank ≤ 8)
- [x] Dense over leading dims; `autograd.Linear(x, w, b)` builds one from
      existing weights (nil `b` gives no bias)
- [x] `Softmax` over the last axis
- [x] `Normalize` (LayerNorm/RMSNorm without affine); `autograd.LayerNorm` and
      `autograd.RMSNorm` wrappers
- [x] Activations: `act.GELUTanh`, `act.QuickGELU`, `act.SiLU`
- [x] Gather rows: no new op, use `Reshape` + `EmbeddingFrom` (see design)
- [x] Scale: folded into `MatMul`
- [x] `autograd.Attention(q, k, v, heads, scale, mask)` and
      `autograd.CausalMask(T)`. A CLIP-style pre-LN causal attention block is
      checked against a direct float64 implementation
      (`TestAttentionMatchesReference`).

Not done, deliberately:
- **Performance.** The wgpu MatMul is a plain 16×16 tiled kernel (one output
  per thread), and the CPU paths are simple loops. Profile once CLIP-L runs
  end to end.
- **Inference-only allocation.** Done later; see open questions.

## Phase 2: CLIP tokenizer
- [x] `bpe.CLIPTokenizer` in `bpe/clip.go`, with the vocab and merges
      embedded (`bpe/clip_{vocab.json,merges.txt}`, copied from ComfyUI). It
      mirrors the HF tokenizers pipeline (transformers 5 `CLIPTokenizer` is
      tokenizers-backed; ftfy is not involved): split out literal
      `<|startoftext|>`/`<|endoftext|>`, then NFC, then whitespace runs → one
      space, then lowercase (with U+0130 İ → `i̇`, matching Rust's full
      lowercase mapping), then the split regex, then GPT-2 byte alphabet, then
      BPE by merge rank with `</w>` on the last symbol. It's a separate
      implementation from the GPT-2 code in `bpe.go`, whose byte mapping
      (`+256` per rune) isn't GPT-2's real `bytes_to_unicode`.
- [x] `EncodeContext`: BOS + ids + EOS, truncate to 77 (keeping EOS), pad
      with EOS. ComfyUI splits overflow into more 77-token chunks, but Flux
      only uses the first chunk's pooled output, so truncation is equivalent
      for unweighted prompts. Phase 6's `models/comfy` does ComfyUI's
      own chunking, which differs when weighted segments move to the next
      chunk.
- [x] Matches HF on all 18 golden prompts (`TestCLIPTokenizerMatchesHF`). I
      checked that removing NFC or the İ case makes it fail. About 13 µs per
      prompt.
- Not supported: ComfyUI's prompt-weighting syntax (`(word:1.2)`) and
  `embedding:` references. Weights don't affect Flux's pooled CLIP output
  anyway, but they do change the T5 sequence.

## Phase 3: CLIP-L text model
Package `models/clip` (`clip.Load`, `clip.CLIPL`, `Model.Build`,
`Graph.SetTokens`).
- [x] Weight loading by HF tensor name into frozen `autograd.Concrete`
      values (F16 → fp32). `Model.Parameters()` lists them all, so a finetune
      can set `Trainable`.
- [x] Token embedding + position embedding (looked up with `EmbeddingFrom` on
      positions 0..T-1, so any T ≤ 77 works), 12 pre-LN layers built from
      `autograd.Attention`/`Linear`/`LayerNorm`/`Activate`, final LN, pooled
      output gathered at each sequence's first EOS (host-computed row index,
      `Reshape` + `EmbeddingFrom`). `Graph` exposes every layer's output.
- [x] Matches HF `CLIPTextModel` (`TestMatchesReference`). Max abs error at
      every layer is 1.6e-3; that's on CLIP's BOS outlier feature of about
      850, so it's a relative error of 2e-6. `last_hidden_state` is off by
      4.6e-5 and `pooled` by 1.4e-5. Changing the activation to GELUTanh
      makes the test fail (pooled error 4.0).
- [x] Runs on both simdops and wgpuops. One forward pass of 3×77 tokens
      plus load takes 15 s on simd and 0.8 s on wgpu.
- [x] `TestPrefixMatchesFullSequence`: because of the causal mask, an 8-token
      graph must reproduce the first 8 positions of the 77-token graph.
- [x] `TestGoldenTokens`: `bpe.CLIPTokenizer.EncodeContext` on the golden
      prompts gives exactly the golden `input_ids`, so tokenizer + model is
      the same end to end as ComfyUI.
- Memory: fixed since. A frozen graph now gets no DJDY buffers, and
  `autograd.Infer` recycles activation buffers.

## Phase 4: T5 tokenizer
Package `sentencepiece` (`NewT5Tokenizer`, `LoadHFJSON`, `Encode`,
`EncodeFlux`), with ComfyUI's `t5_tokenizer/tokenizer.json` embedded.
- [x] SentencePiece Unigram from `tokenizer.json`, reproducing HF
      tokenizers (Rust) behavior, quirks included:
      - Added tokens (`<pad>`, `</s>`, `<unk>`, `<extra_id_N>`) are split out
        of the raw text first; each text segment between them is normalized
        and gets its own leading `▁` (so `hello</s>world` → `▁hello </s>
        ▁world`). An empty segment gives no tokens.
      - Normalizer: the precompiled charsmap (a Darts double-array trie,
        parsed in `charsmap.go`), then strip right, then ` {2,}` → `▁`.
        tokenizers looks up each grapheme cluster shorter than 6 bytes whole,
        takes the *shortest* matching prefix, and replaces the *whole*
        cluster with it (so `Ａ́` → `A`, dropping the accent). Longer
        clusters go code point by code point. Grapheme segmentation uses
        `github.com/rivo/uniseg`.
      - Metaspace: spaces → `▁`, prepend `▁`, split before each `▁`.
      - Viterbi over byte offsets with f64 scores. A character no piece
        covers is `<unk>` with score min − 10, and runs of `<unk>` are
        fused. Ties go to the earliest-starting last piece.
      - `LoadHFJSON` rejects any tokenizer.json whose pipeline differs from
        this one, so a different model can't silently tokenize wrong.
- [x] `EncodeFlux`: ids + EOS (1), padded with 0 to at least 256 and never
      truncated, as ComfyUI's Flux `T5XXLTokenizer` does.
- [x] Matches HF `T5TokenizerFast` on all 24 golden prompts
      (`sentencepiece/testdata/t5_tokens.json`; I added T5-specific cases:
      special tokens, runs of spaces, grapheme clusters, control and
      zero-width characters). Removing each quirk makes the test fail
      (per-cluster lookup, the 6-byte limit, shortest vs longest prefix, unk
      fusing, the prefix `▁`, the right strip). Not covered: Viterbi tie
      order, since exact score ties seem not to occur. About 26 µs per
      prompt.

## Phase 5: T5-XXL encoder
Package `models/t5` (`t5.Load`, `t5.XXL`, `Model.Build`, `Graph.SetTokens`,
`RelativePositionBucket`). Test helpers shared with `models/clip` are in
`models/internal/golden`.
- [x] Relative position buckets reproduce HF's float32 log-and-truncate
      exactly (checked for every offset −255..255 against
      `relative_buckets` in the golden file). The bias `[H, T, T]` is
      `EmbeddingFrom(bucket ids, table)` + `Permute`, built once and shared
      by all blocks.
- [x] 24 pre-RMSNorm blocks (unscaled attention with the position bias, no
      biases anywhere, gated GELU-tanh FFN), final RMSNorm. `Config.Layers`
      can load just the first N blocks.
- [x] Memory: large weights stay F16 on the accelerator (`ConcreteF16`).
      Measured on the RTX 5080: about 9.2 GiB of VRAM for the model plus a
      2×256-token `Infer` pass (weights are 9.16 GiB). The host keeps a
      copy of the F16 bits in `Value.InitF16` (9.8 GB; process peak RSS
      19 GB).
- [x] Matches HF `T5EncoderModel` (fp32 from the same F16 weights) on the
      GPU: hidden states after blocks 0, 1 and before block 23 to 1.6e-6
      relative (block 23's input reaches 2.3e5); `last_hidden_state` to
      1.4e-4 relative (8.5e-4 absolute). That's float32 rounding of the
      2e5-scale activations amplified by the final RMSNorm's division by a
      row RMS as small as 98; see the comment in the test. Scaling attention
      by 1/√64 makes the test fail (error 8.5).
- [x] CPU (simdops) checks block 0 only: it takes 75 s for 2×256 tokens,
      because simdops is single-threaded. Skipped with `-short`.
- [x] `EncodeFlux` on the golden prompts gives the golden `input_ids`.
- Speed: 1.5 s per 2×256-token pass on the GPU, 11 s for the first pass
  (uploading the weights), 9 s to read the checkpoint.

Follow-ups:
- DONE in Phase 6: `Value.DropInit` drops host copies after upload, and
  `clip.Encoder`/`t5.Encoder` use it. Peak RSS is still about 18 GB while
  loading (checkpoint read plus upload), but steady state is small.
- simdops is single-threaded. Parallelize Dense and MatMul over rows if
  CPU inference matters.

## Phase 6: Flux conditioning glue — DONE (2026-12-06)
- [x] `models/comfy`: ComfyUI's prompt weighting (`(x)`, `(x:w)`, `\(`),
      per-segment tokenization, chunking (max_word_length 8), empty-prompt
      tokens, and `ApplyWeights` (`z=(z-e)*w+e`). Matches ComfyUI's own
      functions on the prompts in `testdata/comfy_prompts.json` (written by
      the golden script's `tokens` subcommand). `embedding:` is rejected.
- [x] `clip.Encoder` and `t5.Encoder`: upload weights once, drop host
      copies, encode token batches with `autograd.Infer`.
- [x] `flux.TextEncoders.Encode(clipPrompt, t5Prompt, guidance)` →
      `Conditioning{Txt [T,4096], Vec [768], Guidance}`, as
      `CLIPTextEncodeFlux`: CLIP pooled output of the first chunk,
      unweighted; T5 weighted against the empty prompt (batched with it).
- [x] Matches ComfyUI itself (`load_clip` with `CLIPType.FLUX`, fp32, CPU)
      on 6 cases (`python/gen_text_encoder_golden.py flux`): vec ≤3.3e-6
      relative, txt ≤3.2e-4 relative (5e-4 tolerance, as in Phase 5). The
      test takes about 30 s with loading, needs about 9.5 GiB free VRAM.
- [ ] Optional: a cmd to cache encodings for a caption dataset (for finetuning).

# Part 2: Flux image generation

## Reference material

- ComfyUI sources (`~/project/ComfyUI/`):
  - `comfy/ldm/flux/model.py`: the DiT forward, patch packing
    (`b c (h ph) (w pw) -> b (h w) (c ph pw)`, patch 2), img/txt ids.
  - `comfy/ldm/flux/layers.py`: `timestep_embedding`, `MLPEmbedder`,
    `Modulation`, `DoubleStreamBlock`, `SingleStreamBlock`, `LastLayer`.
  - `comfy/ldm/flux/math.py`: `rope`, `apply_rope`, `attention`.
  - `comfy/ldm/modules/diffusionmodules/model.py`: the VAE `Decoder`.
  - `comfy/latent_formats.py` (`Flux`: scale 0.3611, shift 0.1159),
    `comfy/model_sampling.py` (`ModelSamplingFlux`, `flux_time_shift`),
    `comfy/samplers.py` (`simple` scheduler), `comfy/k_diffusion/sampling.py`
    (`sample_euler`), `comfy_extras/nodes_model_advanced.py`
    (`ModelSamplingFlux` node).
  - `comfy/supported_models.py` `Flux`: renames `*_norm.scale` to
    `*_norm.weight` on load. The checkpoints use `.scale`.
- Checkpoints in `~/project/ComfyUI/models/`:
  - `diffusion_models/flux1-dev.safetensors`: BF16, 780 tensors, 23.8 GB.
  - Several finetunes at 23.8 GB (16-bit). Check each one's dtype (BF16 or
    F16) before relying on it.
  - fp8 "scaled" variants at 11.9 GB (`flux1-krea-dev_fp8_scaled`): F8_E4M3
    weights with per-tensor `scale_weight` and `scale_input`, the rest F16/F32.
  - A GGUF Q6_K variant (not planned).
  - `vae/ae.safetensors`: F32, 244 tensors (encoder and decoder).

### Flux-dev DiT

| | |
|---|---|
| width / heads | 3072 / 24 (head dim 128) |
| blocks | 19 double-stream (separate txt and img weights, joint attention), then 38 single-stream (on txt‖img) |
| inputs | `img_in` 64 → 3072 (packed latent), `txt_in` 4096 → 3072 (T5) |
| vec | `time_in(emb(t)) + guidance_in(emb(g)) + vector_in(clip_pooled)`. Each is an MLPEmbedder (Linear, SiLU, Linear); `emb` is the 256-dim sinusoidal `timestep_embedding` of the value × 1000 |
| modulation | `Linear(SiLU(vec))` chunked into shift/scale/gate triples: 6 per stream in double blocks, 3 in single blocks |
| norms | LayerNorm without affine, eps 1e-6, then `(1 + scale) ⊙ x + shift`; QK norm is RMSNorm with a learned `scale` |
| attention | over txt‖img (txt first), RoPE on q and k, scale 1/√128 |
| RoPE | 3 axes with dims (16, 56, 56), θ = 10000. img ids are (0, row, col) per 2×2 patch; txt ids are 0 |
| MLP | 3072 → 12288 → 3072, GELU-tanh. Single blocks fuse it: `linear1` 3072 → 3·3072 + 12288, `linear2` on concat(attn, gelu(mlp)) |
| output | `final_layer`: adaLN (shift, scale), LN, Linear → 64, img tokens only |

11.9B params. Tokens at 1024×1024: 4096 img + 512 txt (T5 pads to 256, and
long prompts go past 512).

### VAE (decoder)

16 latent channels, 8× downsampling. The decoder: `conv_in` 16 → 512; mid
block (ResNet, single-head attention at 512 channels, ResNet); four up levels
(channel multipliers 1, 2, 4, 4 × 128; 3 ResNet blocks each; nearest 2×
upsample + conv between levels); GroupNorm(32, eps 1e-6) + SiLU + `conv_out`
→ 3. Input latent is `z / 0.3611 + 0.1159`. Check this against the source
when implementing.

### Sampling (ComfyUI's default Flux-dev workflow)

FluxGuidance 3.5, KSampler `euler` / `simple`, 20 steps, cfg 1.0, so one DiT
forward per step and no negative prompt.

- Schedule: `sigma(t) = flux_time_shift(mu, 1, t)`, with mu = 1.15 by default
  or, with the `ModelSamplingFlux` node, interpolated from 0.5 at 256 tokens
  to 1.15 at 4096 tokens. The `simple` scheduler picks `steps` entries from
  the 10000-entry sigma table, then appends 0.
- The model's timestep is sigma. Euler: `x ← x + (σ_next − σ) · v`.
- Confirm the details (noise scaling at σ = 1, empty-latent handling) against
  the source in Phase 11.

## Constraints that shape the plan

Measured or computed for the RTX 5080 (16 GiB VRAM, of which other apps
typically use 4–7 GiB) and 60 GB RAM:

- **Weights don't fit.** The DiT is 23.8 GB at 16 bits and 11.9 GB at fp8.
  T5-XXL (9.2 GiB) and the DiT can never be resident together, so encode
  the text, close the encoders, then load the DiT.
- **Buffer limits.** `wgpuops` calls `RequestDevice(nil)` and gets WebGPU's
  default limits (256 MiB max buffer). At 1024² several tensors are bigger
  than that:

  | Tensor | Size |
  |---|---|
  | single block `linear1` output, 4608 × 21504 f32 | 396 MB |
  | attention scores, 24 × 4608² f32 | 2.04 GB |
  | VAE activations at full resolution, 128 ch × 1024² f32 | 537 MB |
  | VAE mid attention, 16384² f32 | 1.07 GB |

  The adapter probably allows much larger buffers, so request its limits.
  Attention needs a memory-efficient formulation regardless.
- **Compute.** One step at 1024² is about 69 TFLOP: 56 for the linears and
  13 for attention. (This first said 125, an overestimate.) The wgpu MatMul is a plain
  16×16 kernel, so expect tens of seconds per step until it's optimized.
  Do correctness work at 256² and 512².
- **References.** The whole DiT at fp32 on the CPU needs 48 GB, too much
  next to everything else in 60 GB. The golden generator should run the
  model block by block, loading each block's weights from the safetensors
  file just before it runs.

## Phase 7: Large-model infrastructure — DONE (2026-12-06)
Branch `flux-impl`.
- [x] **Buffer limits.** `wgpuops` now requests the adapter's limits, but
      that alone did nothing: gogpu/wgpu's Vulkan backend never set
      `MaxBufferSize` from the hardware, so every Vulkan adapter reported
      WebGPU's 256 MiB default (still true in v0.35.6). Fixed in a local
      branch of the library, `vulkan-max-buffer-size` in `../go-wgpu`
      (commit c1f988d, based on v0.35.5). It reports `maxMemoryAllocationSize`,
      capped by maintenance4's `maxBufferSize`, as Rust wgpu-hal does. This
      repo uses it through a `go.work` (`use . ../go-wgpu`), which is
      gitignored because it names a local checkout. Without it, everything
      still works, but tensors are limited to 256 MiB and the error says so.
      The RTX 5080 now reports 1 TiB, and a 2.5 GiB buffer round-trips
      correctly.
- [x] **BF16 storage**, generalizing F16: `tensor.BF16`,
      `Accelerator.Alloc16(dtype, …)`/`Upload16` (replacing
      `AllocF16`/`UploadF16`), `autograd.Concrete16`, `Read16`. wgpuops
      kernels for both formats come from `w16Variant`. Results are
      bit-identical to F32 on the widened weights (`Test16BitWeights` in
      `toolbox` and `toolbox/autograd`). A mutation of the BF16 unpacking is
      caught.
- [x] **Upload bandwidth.** `Queue.WriteBuffer` allocates a dedicated staging
      buffer per large write, and `UploadF16` repacked on the CPU: 1.1 GB/s
      for 16-bit uploads. Uploads of 1 MiB or more now go through two
      reused 128 MiB mapped staging buffers (`wgpuops/upload.go`), and
      `Upload16` writes its input's bytes directly: about 7 GB/s. That's
      about 3.4 s per step to stream all of Flux's 23.8 GB.
- [x] **Streaming mechanism.** `autograd.Inferrer` keeps its tensor pool
      between `Infer` calls, so re-running a graph allocates nothing.
      `Value.Set16` re-uploads a 16-bit leaf in place. A model can build one
      double-block and one single-block graph and, for each block, `Set16`
      its weights and `Infer`. The Flux loop itself is Phase 9.
- [x] F8_E4M3 storage (2026-12-07; `tensor.F8E4M3`, `Alloc8`/`Upload8`,
      `autograd.Concrete8`/`Set8`, `View8`), computing in float32. The
      kernel decodes through `unpack2x16float`, so subnormals (31% of
      cyberrealisticFlux_v25) are exact.
- [ ] Not done: *scaled* fp8 (a `scale_weight` per matrix, as in
      `flux1-krea-dev_fp8_scaled`). `LoadDiT` rejects it.
- Sequencing T5 and the DiT (they can't share VRAM) is Phase 12's command.

Follow-ups:
- File the max buffer size fix upstream (gogpu/wgpu) and drop the `go.work`
  once a release has it. That's for you to do: it's an outward-facing PR.
- Staged uploads are limited by the CPU copy into mapped memory, about
  11 GB/s, and splitting it across goroutines didn't help. Ways to cut
  streaming time if it matters: keep as many blocks resident as fit, and
  overlap the next block's upload with the current block's compute (the
  two staging buffers already allow some).

## Phase 8: New ops — DONE (2026-12-06)
Each op is checked against a float64 reference on both backends, and its
autograd node by finite differences, as in Phase 1.
- [x] `Accelerator.Slice`/`SliceInto` (one kernel; each is the other's
      backward pass), and autograd `Slice`, `Split`, `Concat` (an input may
      repeat).
- [x] `Accelerator.Rope` and autograd `Rope`/`RopeAngles`: x is
      `(batch..., T, H, D)`, cos/sin are `(T, D/2)`, and pairs are adjacent
      (`x[2j], x[2j+1]`), as in ComfyUI's `apply_rope1`. Backward is the
      inverse rotation. Angles are computed in float64 on the host, as
      ComfyUI's `rope` does.
- [x] `autograd.HeadAttention(q, k, v, scale, chunk)` on `(B, H, T, Dh)`,
      processing queries in chunks. Under `Infer`, only one chunk's scores
      exist at a time (checked by counting allocations). No mask: Flux and
      the VAE don't need one. Not a fused kernel; see Later.
- [x] `autograd.GroupNorm` (NHWC) and `autograd.Upsample2x`, both composed
      from existing ops (Permute/Normalize, and Concat), so no new kernels
      and free gradients. GroupNorm costs four copies of its input. That's
      fine for the VAE (about 0.1 s in total at 1024²), but worth fusing if
      it ever matters.
- [x] **The Conv2D bug is fixed.** Root cause: gogpu's Vulkan backend
      reports only the x dimension's workgroup limit (2³¹−1 on NVIDIA, whose
      y and z limits are 65535), so `tiledGrid` never folded the grid, and
      the dispatch silently ran only part of it. wgpuops now clamps the
      limit to 65535, and the go-wgpu branch reports the minimum over the
      three dimensions (commit caad815). Every test in the repo now passes.
- Not needed: modulation works with suffix broadcast at batch 1. Flux's
  `(1 + scale)` can be folded into the modulation Linear's bias at load
  time. Timestep embeddings are computed on the host.

## Phase 9: Flux DiT (`models/flux`) — DONE (2026-12-06)
- [x] `LoadDiT(acc, path, Dev)` memory-maps the checkpoint
      (`array.MapSafeTensors`, zero-copy 16-bit views). The embedders and
      final layer stay resident; each block's weights are uploaded just
      before it runs (`Value.Set16`) into one shared double-block graph and
      one shared single-block graph, run with an `Inferrer`. Norm scales and
      biases are F32.
- [x] Embedders, `vec`, timestep embedding (float32, as ComfyUI), and the
      RoPE tables (`ropeTables`, float64 angles): exact against ComfyUI.
- [x] DoubleStreamBlock, SingleStreamBlock, final layer; `Pack`/`Unpack`
      (exact). Attention uses `HeadAttention` with 512-query chunks.
- [x] Golden: `python/gen_flux_golden.py dit` (fp32 CPU, ComfyUI's own
      modules, loading one block at a time; 42 s, 25 GB RSS). Test
      `TestDiTMatchesComfyUI` (needs `ML_FLUX_DIR=~/project/ComfyUI/models`)
      compares every traced activation on the GPU. Relative error (against
      the tensor's max) stays 1e-6 to 1e-5 through all 57 blocks, though the
      text stream reaches 2×10⁵; the output is 1.8e-4.
- Note: the QK RMSNorm epsilon is fp32 machine epsilon (2⁻²³), because
  ComfyUI uses `torch.nn.RMSNorm` without an eps; BFL's reference uses 1e-6.
  We follow ComfyUI.
- Other checkpoints (2026-12-07): BF16, F16 or unscaled F8_E4M3, with or
  without the `model.diffusion_model.` prefix. `LoadDiT` checks names,
  shapes and dtypes up front. `TestFP8DiTMatchesComfyUI` checks
  cyberrealisticFlux_v25 (all fp8): output within 1.5e-4 relative. It takes
  3.6 s per step at 256² and 24 s at 1024².
- Speed at 256² (512 tokens): about 5.2 s per step, mostly streaming the
  23.8 GB of block weights (see the Phase 7 follow-ups). Not optimized yet.

## Phase 10: VAE decoder — DONE (2026-12-06)
- [x] `LoadVAE(acc, path, FluxVAE)` reads the decoder from `ae.safetensors`
      (all F32, resident), reordering conv weights to (out, kh, kw, in).
      New `autograd.Conv2D` builds a convolution from given weights.
- [x] `VAE.Decode(latent (16, h, w))` → image `(8h, 8w, 3)` in [0, 1]:
      un-scaling (`z / 0.3611 + 0.1159`), conv_in, mid block (ResNet,
      single-head attention over the pixels via `HeadAttention` with
      1024-query chunks, ResNet), four up levels, GroupNorm + SiLU +
      conv_out, then `(x + 1) / 2` clamped. Checked against the source: the
      architecture notes above were right.
- [x] Golden: `python/gen_flux_golden.py vae` (ComfyUI's `Decoder`, fp32
      CPU, random 64×64 latent → 512²). `TestVAEMatchesComfyUI`: relative
      error ≤ 8e-6 at every level, and 7e-6 on the image. 1 s per decode at
      512² (steady state).
- [x] 1024² fits: `TestVAEDecodes1024` peaks at about 4 GB of VRAM and takes
      4.4 s. It first ran out of memory: the `Inferrer` pooled tensors by
      shape and never freed them, which would have needed 19.6 GB (the
      composed GroupNorm makes many distinct shapes). Fixed in the
      `Inferrer`: tensors are pooled by size and reshaped to fit (new
      `Accelerator.Reshape`, which relabels storage), and a tensor of a size
      no later node needs is freed before anything new is allocated. A
      repeated graph (the DiT's blocks) still allocates nothing on later
      calls; the DiT step time didn't change. No tiled decoding needed.

## Phase 11: Sampling — DONE (2026-12-06)
- [x] Packing, unpacking (`Pack`/`Unpack`, Phase 9) and the img/txt ids
      (folded into `ropeTables`).
- [x] `Shift(width, height, max, base)` (the `ModelSamplingFlux` node) and
      `Sigmas(shift, steps)` (its 10000-entry table + the `simple`
      scheduler): bit-identical to ComfyUI for six sizes/step counts, with
      and without the node. That needs PyTorch's float32 order of operations:
      `scalar / tensor` is a reciprocal then a multiply (plain division
      gets 8 sigmas wrong). At 1024² the node's shift equals the default
      1.15.
- [x] `SampleEuler(model, noise, sigmas, FluxVAE, step)`: CONST's noise
      scaling (σ₀ = 1, so x = noise), and k_diffusion's `sample_euler`
      arithmetic (`denoised = x − vσ`, `d = (x − denoised)/σ`, `x += d·dt`).
      Matches ComfyUI to 1 ulp with a stand-in model.
- [x] `DiT.Velocity(txt, y, guidance)` adapts the DiT (pack → Forward with
      timestep σ → unpack).
- [x] Golden: `gen_flux_golden.py sample`, 2 real Euler steps at 256² in
      fp32 (1 min). `TestSampleMatchesComfyUI`: velocities and final latent
      within 7e-5 relative.
- [ ] Optional, not done: reproduce ComfyUI's seeds (PyTorch's CPU `randn`:
      mt19937 + its normal transform). Not needed to generate images, only
      to compare with ComfyUI's images seed for seed.

## Phase 12: End to end — DONE (2026-12-06)
- [x] `go run ./cmd/flux-generate -model path/to/flux1-dev.safetensors
      -prompt … [-seed N] [-steps 20] [-guidance 3.5] [-size 1024x1024]
      [-o out.jpg]`: text encoders on the GPU, then closed; DiT + Euler
      sampler, then closed; VAE; JPEG (or PNG for `.png`), 8-bit as
      ComfyUI's SaveImage converts (truncating). `-clip`, `-t5` and `-vae`
      default to ComfyUI's layout next to `-model`'s directory. Noise from
      Go's PCG, seeded.
- [x] Results look right (a fox at 512², a reading nook at 1024²).
      Timings on the RTX 5080: encoding 13 s; 512² 8.7 s/step, 3m18s total;
      1024² about 26 s/step, 8m58s total.
- [ ] Not done: comparing a full 20-step image against ComfyUI's with the
      same noise. Needs ComfyUI's seeds reproduced (Phase 11's optional
      item) or a `-noise` input file. The 2-step golden
      (`TestSampleMatchesComfyUI`) already checks the pipeline numerically.
- T5-XXL needs about 10 GB of free VRAM; with other apps holding more than
  about 6 GB, loading fails (the error says so). A CPU fallback was tried
  and dropped: simdops is single-threaded, and T5 took over 10 minutes.
  Fixes, if this matters: stream T5's blocks as the DiT does, or
  multithread simdops.

## Later
- **Performance:** a register-blocked MatMul, a fused attention kernel, and
  maybe `shader-f16` or subgroup matrix ops. simdops multithreading.
  Overlap streaming the DiT's next block with the current block's compute;
  keep as many blocks resident as fit. A fused GroupNorm for the VAE.
- Streaming T5-XXL's blocks, so text encoding works with less free VRAM.
- Batch > 1 (modulation needs `[B, 1, D]` broadcast), Flux-schnell (no
  `guidance_in`, 4 steps), img2img (needs the VAE encoder).
- **LoRA finetuning:** the VAE encoder; a conditioning cache for captions
  (Phase 6's optional item); LoRA adapters on Dense; gradients through
  streamed frozen weights (`BackpropDjdx` already takes 16-bit `w`);
  activation checkpointing.
- **Cooperative matrices in WGSL.** Rust wgpu has an experimental extension
  for them, which go-wgpu (a port of it) could follow:
  <https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices/index.html>.
  It adds `Features::EXPERIMENTAL_COOPERATIVE_MATRIX`,
  `Adapter::cooperative_matrix_properties()`, and in WGSL
  `enable wgpu_cooperative_matrix;`, `coop_mat16x16<f16, A>`,
  `coopLoad`/`coopLoadT`, `coopStore`/`coopStoreT` and `coopMultiplyAdd`.
  - **Not in Go yet** (checked 2026-12-07: gogpu/wgpu 01d4dfa, gogpu/naga
    613f05f, v0.22.7). naga accepts the `enable` line, but `coop_mat*` types
    don't parse; it tracks the gap as `PARITY-UPSTREAM-001`. wgpu has only the
    generated Vulkan bindings: no feature flag, no properties query, and it
    doesn't enable the Vulkan extension. Our fork's `cooperative-matrix`
    branch does that last part, for SPIR-V shaders.
  - **Types.** The Rust page only shows f16 and f32 matrices, and loads whose
    buffer has the matrix's element type. Our prototype loads fp8 or bf16
    weights and f32 activations, and converts them to bf16 in the shader. A
    WGSL version would need bf16/fp8 additions, or f16 weights and
    activations. f16 overflows above 65504, and Flux's activations reach
    226,000, so plain f16 won't do.
  - **Porting it** means naga's parser, IR, validator and SPIR-V writer, plus
    wgpu's feature flag and properties query. naga already has Rust's test
    shaders and expected IR for it.

# Decisions, issues, and log

## Open questions / decisions

- **fp16 storage on the accelerator: DONE (2026-12-06).** Phases 0–4 use
  fp32 throughout. Weights can now be stored as **F16 with fp32 compute**:
  `tensor.DType` (`F32`/`F16`), `Accelerator.AllocF16`/`UploadF16`, and
  `autograd.ConcreteF16(bits, shape...)`. F16 is accepted only as the `w`
  operand of `Dense`, `BackpropDjdx` (so gradients flow through frozen F16
  weights, e.g. for LoRA later), and `Embedding`; everything else returns
  an error. On wgpu, weights are packed in `u32` and read with
  `unpack2x16float`, so `shader-f16` isn't needed. The F16 kernels are
  generated from the F32 ones (`wgpuops/f16.go` `f16Variant`). Results
  are bit-identical to the F32 kernels on the widened weights.
  - Why: target machine is an RTX 5080 (16 GB VRAM) with 60 GB RAM. CLIP-L is
    0.5 GB at fp32, so it doesn't need fp16. T5-XXL is 19.6 GB at fp32 and
    9.8 GB at fp16, so it only fits in fp16. Computing fully in fp16 is not
    the goal: T5 is known to overflow in fp16.
  - The device reports a 256 MiB max buffer size (bindings can be 4 GB).
    T5's token embedding is 263,192,576 bytes in F16, which just fits;
    it would not in F32. Allocation now checks this limit.
  - Flux-dev is 24 GB even at 16 bits, so it needs weight streaming and/or
    fp8 storage: Phase 7. `f16Variant`'s approach (rewrite the weight
    reads) extends to BF16 and other packed formats.
- **Inference-only allocation: DONE (2026-12-06).** `ForwardEvaluate`
  allocates only outputs; `Allocate`/`Backpropagate` give DJDY only to
  roots and nodes on a path to something trainable, so a frozen graph has
  no gradient memory. `autograd.Infer(acc, roots)` is a forward pass that
  recycles each intermediate's tensor once its consumers have run (pooled
  by size since Phase 10, reshaped to fit, with sizes no longer needed
  freed before new allocations), so peak memory is the live activations; afterwards only the
  leaves and roots hold values. No `Free` (which syncs the GPU) inside the
  pass.
- **TODO: make test inputs self-provisioning.** Today the large-file tests
  need the checkpoints from a ComfyUI install (`ML_TEXT_ENCODERS_DIR`), and
  the golden outputs need someone to run `python/gen_text_encoder_golden.py`
  with ComfyUI's venv first. Come back and make everything the tests need
  downloadable at test time, or by one `go run ./cmd/...` step (fetch the
  checkpoints and pre-generated goldens from a known location, verify
  hashes, cache them). Tests should then skip with a message pointing at that
  command, not silently depend on a local ComfyUI checkout.
- **Op granularity.** Should attention be one fused op or built from
  MatMul/Softmax primitives? Primitives are simpler to gradient-check; a fused
  op is faster. Start with primitives. (Now both: `FusedAttention` for
  inference, primitives for training.)

## Known unrelated issues

- None. (The wgpu Conv2D failure on large images was fixed in Phase 8.)

## Session log

- 2026-12-05: Created branch and this tracker. No code yet.
- 2026-12-05: Decided fp32-first / fp16-storage-later. Phase 0: safetensors
  reader + fp16/bf16 conversion done and tested against both real
  checkpoints.
- 2026-12-05: Phase 1 done (skipped ahead of the Phase 0 golden-output
  script; the ops are tested against float64 references instead). Next:
  the golden-output script (needed to verify Phase 3), then Phase 2, the
  CLIP tokenizer.
- 2026-12-06: Golden-output script done, with goldens for both models.
  Phase 2 (CLIP tokenizer) done. Next: Phase 3, the CLIP-L model. Before
  running goldens, regenerate them with
  `python/gen_text_encoder_golden.py clip` (they're gitignored).
- 2026-12-06: Phase 3 (CLIP-L model) done and matches PyTorch on both
  backends. Added the TODO about self-provisioning test inputs. Next:
  Phase 4 (T5 tokenizer). Before Phase 5, do fp16 weight storage and
  inference-only allocation (no DJDY for frozen graphs).
- 2026-12-06: Phase 4 (T5 tokenizer) done. Next: fp16 weight storage and
  inference-only allocation, then Phase 5 (T5-XXL encoder). The model test
  should also check `EncodeFlux` against the golden `input_ids`, as
  `models/clip` does.
- 2026-12-06: F16 weight storage and inference-only allocation done
  (`autograd.Infer`, `ConcreteF16`). Phase 5 (T5-XXL encoder) done: matches
  PyTorch on the GPU in 9.2 GiB of VRAM, 1.5 s per 2×256-token pass. Next:
  Phase 6 (Flux conditioning glue).
- 2026-12-06: Phase 6 (Flux conditioning glue) done: `models/comfy`,
  `clip.Encoder`, `t5.Encoder`, `flux.TextEncoders`, matching ComfyUI's
  `CLIPTextEncodeFlux` on all 6 golden cases. Remaining: the optional
  caption-cache command, and the self-provisioning test inputs TODO.
- 2026-12-06: Text encoders (Part 1) complete. Tracker renamed from
  `clip-implementation-tracker.md` and extended with Part 2, the plan for
  end-to-end Flux image generation (Phases 7–12). Next: Phase 7, starting
  with the device limits and BF16 storage.
- 2026-12-06: Part 2 done, Phases 7–12. Flux-dev generates images end to
  end: `cmd/flux-generate`. Each piece matches ComfyUI in fp32 (DiT, VAE,
  sampling). Along the way: a go-wgpu fork with Vulkan limit fixes
  (branch `vulkan-max-buffer-size`, used via the gitignored `go.work`;
  filing upstream is yours to do), BF16 storage, weight streaming, and an
  `Inferrer` pool by size. Next, if wanted: performance (see Later), seed
  reproduction for image-level comparison with ComfyUI, then LoRA.
- 2026-12-07: fp8 storage and prefixed checkpoints, for
  cyberrealisticFlux_v25; `flux-generate` takes `-model` and writes JPEG.
- 2026-12-07: Tensor-core experiment, to explain ComfyUI's 30 s against our
  8.5 min at 1024². Our fp32 dense kernel is the main cause. For a
  4352×3072 by 3072×12288 multiply on the RTX 5080:

  | Kernel | Time | TFLOPS |
  |---|---|---|
  | Ours today (fp32, bf16 or fp8 weights) | 106 ms | 3.1 |
  | PyTorch fp32 | 11.75 ms | 28 |
  | Cooperative matrices, fp8 weights | 6.7 ms | 49 |
  | Cooperative matrices, bf16 weights | 5.9 ms | 56 |
  | PyTorch bf16 | 3.0 ms | 110 |

  The winning kernel uses `VK_KHR_cooperative_matrix`: one 32-invocation
  subgroup per workgroup, computing a 64×64 output tile as 4×4 blocks of
  16×16. It multiplies in bf16 and accumulates in f32; buffers keep f32
  activations (bf16 ones weren't faster). Relative RMS error against the
  fp32 kernel is 1.7e-3. The prototype ignores the bias and needs sizes that
  are multiples of the tile. `VK_NV_cooperative_matrix2` was no faster (40
  TFLOPS at best). naga can't compile these, so the kernels must be SPIR-V
  built from GLSL. They need the fork's `cooperative-matrix` branch, and
  bf16 needs `FeatureShaderF16` requested. The kernels aren't in this repo
  yet. Attention wasn't tried. Next, if wanted: production kernels for Dense
  and attention with the fp32 ones as fallback, then weight streaming (about
  2 s per step), which becomes the largest cost.
- 2026-12-07: Tensor cores, part 1: Dense and MatMul in bf16
  (`wgpuops/coopmat.go`, GLSL in `wgpuops/spirv`, recompiled by `go
  generate`). Opt-in with `Accelerator.SetBF16`; `flux-generate` uses it for
  sampling unless `-fp32`. A 1024² step went from 24 s to 4.2 s, and a
  20-step image from 8.5 min to 1m47s. Operands are converted to bf16 in
  a separate pass: converting inside the kernel works on NVIDIA but fails
  Vulkan validation. Against ComfyUI's fp32 reference, the DiT's largest
  output error is 6.1% of the largest output; ComfyUI's own model in bf16 is
  at 8.4%. The fork's `cooperative-matrix` branch gained
  `Adapter.CooperativeMatrixProperties`; without the fork, everything falls
  back to fp32. Next: attention overhead, then weight streaming.
- 2026-12-07: Tensor cores, parts 2 and 3: attention and weight streaming. A
  20-step 1024² image with cyberrealisticFlux_v25 (fp8) now takes 1m17s:
  about 15 s of text encoding, 58 s of sampling, 4 s for the VAE.

  | 1024² step | Time |
  |---|---|
  | fp32 | 24 s |
  | bf16 Dense and MatMul | 4.2 s |
  | and blocks kept on the GPU | 3.0 s |
  | and fused attention | 2.6 s |

  - The DiT keeps as many blocks on the GPU as fit, leaving 1 GiB free: 41 of
    57 at 1024², about all of them at 256². The least free memory seen during
    a 1024² run was 1049 MiB. This needs the fork's
    `Adapter.AvailableDeviceMemory`; without it, every block is streamed.
  - `Accelerator.Attention` (`autograd.FusedAttention`) is for inference only;
    training still uses `HeadAttention`.
  - NVIDIA driver bug: a copy can read stale data after several copies in one
    submission, despite correct barriers. Worked around in
    `wgpuops/transfer.go`, and fixed in the fork with wider barriers.
  - Uploads reach only 6–7 GB/s, though the GPU's copies alone reach 25.
    wgpu's `Buffer.Map` waits for the whole GPU to go idle. Rewriting the
    staging buffers as a ring didn't make steps faster.
  - What's left in a step, timing each kernel alone: Dense 1.26 s, attention
    about 0.65 s, slices 0.17 s, everything else about 0.4 s, and streaming
    the other 16 blocks.
  - The first step takes about 5 s if the checkpoint is in the page cache, and
    10 s if not. Once, right after the full test suite, it took 46 s; that's
    unexplained, and dropping the file from the cache, wholly or in part,
    doesn't reproduce it. Reading ahead with `MADV_WILLNEED` saved 3 s cold
    but cost 1.5 s warm, and `MADV_SEQUENTIAL` was slower, so neither is used.
  - Next, if wanted: text encoding (15 s), then Dense (PyTorch's bf16 kernel
    is about twice as fast), then splitting q, k and v without copies.
- 2026-12-07: Faster text encoding and Dense. The same 20-step 1024² image now
  takes 55 s: 4 s of text encoding, 47 s of sampling, 4 s for the VAE.
  - T5-XXL's weights are uploaded straight from the mapped file
    (`t5.LoadMapped`). Decoding them had taken 12 of the 15 s. Encoding itself
    takes 0.8 s in fp32; bf16 would take 0.14 s, but is less exact, so it isn't
    used.
  - The bf16 kernels were limited by loads from the GPU's L2 cache. With loads
    that hit L1, the old one reached 96 TFLOPS rather than 55. Now 4 subgroups
    share their loads through workgroup memory: 86 TFLOPS for a large Dense
    (PyTorch: 110), and 2.2 s per step. Larger tiles per subgroup ran out of
    registers, and 8 or 16 subgroups were slower.
  - What's left in a step, timing each kernel alone: Dense 0.75 s, attention
    0.69 s (softmax 0.22), slices 0.17 s, everything else about 0.4 s. Streaming
    17 of the 57 blocks overlaps with some of that.
  - Next, if wanted: splitting q, k and v without copies, softmax, and
    streaming. The first two steps also take 3 s more than the rest, while
    blocks are loaded and kept.
- 2026-12-07: LoRAs, for inference (`models/flux/lora.go`, `flux-generate
  -lora FILE[:STRENGTH]`, repeatable). On the DiT they run as extra low-rank
  layers beside the frozen weights, not merged into them as in ComfyUI, so
  fp8 weights aren't rounded again, and finetuning can use the same structure.
  Changes to CLIP-L are merged when it's loaded.
  - Names: those ComfyUI knows for Flux (kohya, diffusers/PEFT, ai-toolkit,
    OneTrainer, SimpleTrainer). A file with any tensor that can't be applied is
    an error. Not supported: T5, biases and norms, DoRA, LoHa, LoKr.
  - Tested with three made-up LoRAs at once, in different formats, against
    ComfyUI's merged weights (`python/gen_flux_golden.py lora`): the output's
    error is 2.3e-4 in fp32, and 2.1e-2 in bf16. **Not yet tried with a real
    LoRA.**
  - A rank 4 LoRA on every block layer adds about 0.6 s to a 2.2 s step at
    1024². That hasn't been profiled.
