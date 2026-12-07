# Flux text encoders (CLIP-L + T5-XXL): implementation tracker

Branch: `clip-impl`. This is a multi-session effort. Update the checkboxes and
the session log at the end of each session.

## Goal

Run the two text encoders that Flux conditions on, in Go, on top of
`toolbox/autograd`. The outputs should match the PyTorch reference
numerically:

- **CLIP-L** (`clip_l.safetensors`) → pooled vector `[B, 768]`. This is the
  EOS-token hidden state after the final LayerNorm, with no `text_projection`.
  It feeds Flux's `vector_in`.
- **T5-XXL encoder** (`t5xxl_fp16.safetensors`) → token sequence
  `[B, ≥256, 4096]`. It feeds Flux's `txt_in`.

Non-goals for now: training or finetuning the encoders. Flux keeps both frozen,
and finetuning can cache their outputs. We still want the ops to have backprop,
because Gemma will need it.

Most of these ops (attention, softmax, LayerNorm/RMSNorm, GELU variants,
gated FFN) are also building blocks for Gemma. Write them generically.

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

## Phases

### Phase 0: Infrastructure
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

### Phase 1: Ops needed by both encoders (and Gemma)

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

### Phase 2: CLIP tokenizer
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

### Phase 3: CLIP-L text model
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

### Phase 4: T5 tokenizer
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

### Phase 5: T5-XXL encoder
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

### Phase 6: Flux conditioning glue — DONE (2026-12-06)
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
  - Later: Flux-dev is 24 GB even at fp16, so it will need fp8 storage or
    layer-by-layer offloading. `f16Variant`'s approach (rewrite the weight
    reads) extends to other packed formats.
- **Inference-only allocation: DONE (2026-12-06).** `ForwardEvaluate`
  allocates only outputs; `Allocate`/`Backpropagate` give DJDY only to
  roots and nodes on a path to something trainable, so a frozen graph has
  no gradient memory. `autograd.Infer(acc, roots)` is a forward pass that
  recycles each intermediate's tensor (pooled by shape) once its consumers
  have run, so peak memory is the live activations; afterwards only the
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
  op is faster. Start with primitives.

## Known unrelated issues

- `TestConv2DConformance` in `toolbox/` fails on the wgpu backend for the
  `x1x1030x1030x1_w2x3x3` stride-1 pad-1 case (`Conv2D.V[24672] = 42`). This
  is already broken on `main` (commit 6d906ec). The value 42 looks like an
  output that was never written; possibly a dispatch-size limit for large
  inputs. Not caused by this branch.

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
