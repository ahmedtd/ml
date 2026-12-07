"""Generate reference outputs for the Go CLIP-L and T5-XXL text encoders.

Run with ComfyUI's venv, which has torch and transformers:

    ~/project/ComfyUI/venv/bin/python -I python/gen_text_encoder_golden.py tokens
    ~/project/ComfyUI/venv/bin/python -I python/gen_text_encoder_golden.py clip
    ~/project/ComfyUI/venv/bin/python -I python/gen_text_encoder_golden.py t5

Subcommands:

  tokens  Token ids for a set of tricky prompts, from the same HF tokenizers
          that ComfyUI uses. Small JSON files that are committed to the repo:
          bpe/testdata/clip_tokens.json and sentencepiece/testdata/t5_tokens.json.

  clip    CLIP-L activations (fp32, CPU) for a few prompts, written to
          testdata/golden/clip_l.safetensors (gitignored).

  flux    ComfyUI's own Flux conditioning (CLIPTextEncodeFlux, fp32 on the
          CPU) for FLUX_CASES, written to testdata/golden/flux_conditioning.safetensors
          (gitignored), with ComfyUI's token/weight lists in the metadata.
          About 30 GB of RAM.

  t5      T5-XXL encoder activations, written to
          testdata/golden/t5xxl.safetensors (gitignored). It peaks at about 30 GB of
          RAM, since the weights are converted to fp32.

The model inputs are built the way ComfyUI builds them for Flux
(comfy/text_encoders/flux.py): CLIP gets BOS + ids + EOS, padded with EOS to 77;
T5 gets ids + EOS, padded with 0 to at least 256. Neither model gets an
attention mask.
"""

import argparse
import json
import math
import os
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
    T5Config,
    T5EncoderModel,
    T5TokenizerFast,
)

COMFY = os.path.expanduser("~/project/ComfyUI")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.environ.get("ML_TEXT_ENCODERS_DIR", os.path.join(COMFY, "models/text_encoders"))

CLIP_TOKENIZER = os.path.join(COMFY, "comfy/sd1_tokenizer")
CLIP_CONFIG = os.path.join(COMFY, "comfy/sd1_clip_config.json")
T5_TOKENIZER = os.path.join(COMFY, "comfy/text_encoders/t5_tokenizer")
T5_CONFIG = os.path.join(COMFY, "comfy/text_encoders/t5_config_xxl.json")

CLIP_BOS, CLIP_EOS, CLIP_LEN = 49406, 49407, 77
T5_EOS, T5_PAD, T5_MIN_LEN = 1, 0, 256

# Prompts for the tokenizer tests. They cover case, punctuation runs,
# contractions, digits, whitespace of various kinds, accents (NFC vs NFD),
# non-Latin scripts, emoji, special-token text, and a prompt long enough to be
# truncated.
TOKENIZER_PROMPTS = [
    "",
    "a photo of a cat",
    "A Photo Of A CAT",
    "a cyberpunk city at night, neon lights, rain-soaked streets, 4k, highly detailed!!!",
    "it's they're we've I'm you'll he'd 'tis",
    "Price: $1,299.99 (20% off) -- call 555-0123 #deal @shop",
    "  leading and trailing spaces  ",
    "tabs\tand\nnewlines\r\nand nbsp　ideographic space",
    "café vs café naïve résumé",
    "日本語のテキスト 한국어 русский العربية",
    "emoji \U0001f600\U0001f389 and \U0001f468‍\U0001f469‍\U0001f467 family",
    "ΟΔΥΣΣΕΥΣ and İstanbul and STRASSE and ẞ",
    "<|startoftext|>hello<|endoftext|> world",
    "((masterpiece)), (best quality:1.2), [blurry]",
    "supercalifragilisticexpialidocious antidisestablishmentarianism",
    "x" * 300,
    " ".join(["word%d" % i for i in range(100)]),
    "ⅠⅡ ①② ½ ² ﬁ ＡＢＣ ™",
    # T5 special tokens, which are split out before normalization.
    "hello</s>world <extra_id_0> x <pad>",
    "</s> starts with a special token <unk>",
    # Runs of spaces, which T5's normalizer turns into a single ▁.
    "multiple   spaces  inside\t\t and   ",
    # Grapheme clusters: a fullwidth letter plus a combining mark (T5's
    # charsmap is applied per cluster), clusters of 6+ bytes, CR LF, and
    # Hangul jamo.
    "Ａ́ x́́́ ẹ̈ \r\n 각",
    "\uff21\u0301\u0301 \uff21\u0301 \u00bd\u0301\u0301 \u2460\u0301",
    "control\u0000chars\u0007and​zero‍width﻿",
]

MODEL_PROMPTS = [
    "a photo of a cat",
    "A cyberpunk city at night, neon lights reflecting on rain-soaked streets, highly detailed",
    "",
]


def clip_ids(tok, prompt):
    ids = tok(prompt)["input_ids"]
    assert ids[0] == CLIP_BOS and ids[-1] == CLIP_EOS, ids
    ids = ids[: CLIP_LEN - 1] + [CLIP_EOS] if len(ids) > CLIP_LEN else ids
    return ids + [CLIP_EOS] * (CLIP_LEN - len(ids))


def t5_ids(tok, prompt):
    ids = tok(prompt)["input_ids"]
    assert ids[-1] == T5_EOS, ids
    return ids + [T5_PAD] * max(0, T5_MIN_LEN - len(ids))


def jsonable(obj):
    """Replaces non-finite floats, which JSON can't represent, with the
    strings "inf", "-inf", and "nan"."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return repr(obj)
    if isinstance(obj, (list, tuple)):
        return [jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    return obj


def write_json(path, obj, compact=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(jsonable(obj), f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        else:
            json.dump(jsonable(obj), f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write("\n")
    print("wrote", path)


# Prompts for ComfyUI's prompt weighting parser.
WEIGHT_PROMPTS = [
    "",
    "plain text",
    "a (red) car",
    "a ((red)) car and (((blue)))",
    "a (red:1.3) car",
    "(a: 1.5 )",
    "(x:1_0) (y:1__0) (z:_1) (w:0x10) (v:inf) (u:-Infinity) (t:nan) (s:1e2) (r:+.5) (q:5.)",
    "(p:0x1p4) (o:1_0.2_5) (n:1e400) (m:\u00a01.5\u3000)",
    "(:1.2) (a:) (a:b) (a:1.2:1.3) (a:1.2 b)",
    "((a):2) ((a:2)) (a (b:0.5) c)",
    "unbalanced ( open and ) close ) ( (",
    "a)b(c",
    "\\(escaped\\) and (real) and \\(mixed)",
    "[square] {curly} <angle>",
    "emoji (😀:1.4) and (café)",
    "(multi\nline:0.8)",
]


def comfy_tokenizers():
    sys.path.insert(0, COMFY)
    import comfy.sd1_clip
    import comfy.text_encoders.flux

    return comfy.sd1_clip, comfy.text_encoders.flux.FluxTokenizer()


def cmd_tokens(args):
    clip = CLIPTokenizer.from_pretrained(CLIP_TOKENIZER)
    t5 = T5TokenizerFast.from_pretrained(T5_TOKENIZER)
    write_json(
        os.path.join(REPO, "bpe/testdata/clip_tokens.json"),
        [{"text": p, "ids": clip(p)["input_ids"]} for p in TOKENIZER_PROMPTS],
    )
    write_json(
        os.path.join(REPO, "sentencepiece/testdata/t5_tokens.json"),
        [{"text": p, "ids": t5(p)["input_ids"]} for p in TOKENIZER_PROMPTS],
    )

    # ComfyUI's own prompt handling, for models/comfy.
    sd1_clip, flux_tok = comfy_tokenizers()

    def weights(p):
        segs = sd1_clip.token_weights(sd1_clip.escape_important(p), 1.0)
        return [[sd1_clip.unescape_important(t), w] for t, w in segs]

    def comfy_tokens(p):
        t = flux_tok.tokenize_with_weights(p)
        return {"l": t["l"], "t5xxl": t["t5xxl"]}

    long_weighted = "cat " * 70 + "(a small red fox in the snow:1.2) and more"
    split_large = "dog " * 60 + "(" + "a very long weighted segment that has many words in it " * 2 + ":0.7) end"
    # Segments of exactly 8 and 7 tokens (ComfyUI's max_word_length is 8) that
    # don't fit in the first chunk: the first is split, the second moves.
    eight = "cat " * 70 + "(one two three four five six seven eight:1.2)"
    seven = "cat " * 70 + "(one two three four five six seven:1.2)"
    write_json(
        os.path.join(REPO, "models/comfy/testdata/comfy_prompts.json"),
        {
            "weights": [{"text": p, "segments": weights(p)} for p in WEIGHT_PROMPTS],
            "tokens": [
                {"text": p, **comfy_tokens(p)}
                for p in TOKENIZER_PROMPTS + WEIGHT_PROMPTS + [long_weighted, split_large, eight, seven]
                if "embedding:" not in p
            ],
        },
        compact=True,
    )


def save(path, tensors, prompts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    save_file(tensors, path, metadata={"prompts": json.dumps(prompts)})
    total = sum(v.numel() * v.element_size() for v in tensors.values())
    print("wrote %s (%d tensors, %.1f MB)" % (path, len(tensors), total / 1e6))


def load_model(cls, cfg, path, rename, meta=False):
    """Builds cls(cfg) and loads a checkpoint into it, converting to fp32.
    rename maps a checkpoint key to a model key, or to None for keys the model
    doesn't use.

    With meta, the model is built on the meta device and the converted
    tensors are assigned to it, so the peak memory is the fp16 checkpoint plus
    one fp32 copy (about 30 GB for T5-XXL), not that plus a randomly
    initialized model. That only works for models whose buffers are all in
    the checkpoint (CLIP's position_ids isn't)."""
    sd = load_file(path)
    for k in list(sd):
        v = sd.pop(k)
        if rename(k) is not None:
            sd[rename(k)] = v.float()
    with torch.device("meta" if meta else "cpu"):
        model = cls(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    model.tie_weights()
    missing = [k for k in missing if model.get_parameter(k).device.type == "meta"]
    if missing or unexpected:
        sys.exit("weight mismatch: missing=%s unexpected=%s" % (missing[:5], unexpected[:5]))
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.device.type == "meta":
            sys.exit("not loaded: %s" % name)
    return model.eval()


@torch.no_grad()
def cmd_clip(args):
    tok = CLIPTokenizer.from_pretrained(CLIP_TOKENIZER)
    with open(CLIP_CONFIG) as f:
        cfg = CLIPTextConfig(**json.load(f))
    cfg._attn_implementation = "eager"
    # transformers 5 dropped the text_model. prefix from CLIPTextModel.
    prefix = "text_model."
    model = load_model(
        CLIPTextModel,
        cfg,
        os.path.join(WEIGHTS, "clip_l.safetensors"),
        lambda k: k[len(prefix) :] if k.startswith(prefix) else None,
    )

    ids = torch.tensor([clip_ids(tok, p) for p in MODEL_PROMPTS], dtype=torch.int64)
    out = model(input_ids=ids, output_hidden_states=True)

    # ComfyUI pools at the first EOS (comfy/sd1_clip.py process_tokens).
    eos = (ids == CLIP_EOS).int().argmax(dim=-1)
    pooled = out.last_hidden_state[torch.arange(ids.shape[0]), eos]
    assert torch.equal(pooled, out.pooler_output)

    tensors = {"input_ids": ids.to(torch.int32), "pooled": pooled, "last_hidden_state": out.last_hidden_state}
    # hidden_states[0] is the embedding output; hidden_states[i] is the output
    # of layer i-1, before the final LayerNorm.
    for i, h in enumerate(out.hidden_states):
        tensors["hidden_states.%d" % i] = h
    save(os.path.join(REPO, "testdata/golden/clip_l.safetensors"), tensors, MODEL_PROMPTS)


@torch.no_grad()
def cmd_t5(args):
    tok = T5TokenizerFast.from_pretrained(T5_TOKENIZER)
    with open(T5_CONFIG) as f:
        cfg = T5Config(**json.load(f))
    cfg._attn_implementation = "eager"
    model = load_model(T5EncoderModel, cfg, os.path.join(WEIGHTS, "t5xxl_fp16.safetensors"), lambda k: k, meta=True)

    prompts = MODEL_PROMPTS[: args.t5_prompts]
    ids = torch.tensor([t5_ids(tok, p) for p in prompts], dtype=torch.int64)
    torch.set_num_threads(os.cpu_count())
    out = model(input_ids=ids, output_hidden_states=True)

    # T5's relative position bucket for each key - query offset from
    # -(T-1) to T-1, as int32 [2T-1]. The bucketing truncates a float32 log,
    # so it's worth checking exactly.
    T = ids.shape[1]
    attn = model.encoder.block[0].layer[0].SelfAttention
    buckets = attn._relative_position_bucket(
        torch.arange(-(T - 1), T),
        bidirectional=True,
        num_buckets=cfg.relative_attention_num_buckets,
        max_distance=cfg.relative_attention_max_distance,
    )

    tensors = {
        "input_ids": ids.to(torch.int32),
        "relative_buckets": buckets.to(torch.int32),
        "last_hidden_state": out.last_hidden_state,
    }
    # hidden_states[i] is the input to block i. Unlike CLIP, HF T5's last
    # entry (24) is after the final norm, the same tensor as
    # last_hidden_state. All of them would be ~200 MB; keep the ones useful
    # for localizing a mismatch: the embeddings, the outputs of the first two
    # blocks, and the input to the last block.
    for i in (0, 1, 2, len(out.hidden_states) - 2):
        tensors["hidden_states.%d" % i] = out.hidden_states[i]
    save(os.path.join(REPO, "testdata/golden/t5xxl.safetensors"), tensors, prompts)


# (clip_l prompt, t5xxl prompt, guidance) cases for the Flux conditioning
# test. They exercise ComfyUI's prompt weighting (nested parentheses, explicit
# weights, escaped parentheses), CLIP chunking (a short weighted segment that
# doesn't fit in the first 77-token chunk starts a new one), a T5 prompt
# longer than 256 tokens (not truncated), and separate CLIP and T5 prompts.
FLUX_CASES = [
    ("a photo of a cat", "a photo of a cat", 3.5),
    (
        "a (red:1.3) sports car parked by ((the ocean)), [sunset], \\(not a weight\\), (blue sky:0.5)",
        "a (red:1.3) sports car parked by ((the ocean)), [sunset], \\(not a weight\\), (blue sky:0.5)",
        4.0,
    ),
    ("cat " * 70 + "(a small red fox in the snow:1.2) and more", "a fox", 3.5),
    ("a long story", " ".join("item%d" % i for i in range(150)), 2.0),
    ("an oil painting of a lighthouse", "A watercolor of a lighthouse at dawn, soft light", 3.5),
    ("", "", 1.0),
]


@torch.no_grad()
def cmd_flux(args):
    """Runs ComfyUI's own Flux text encoding (what CLIPTextEncodeFlux does), in
    fp32 on the CPU."""
    sys.argv = [sys.argv[0], "--cpu", "--fp32-text-enc"]
    sys.path.insert(0, COMFY)
    import comfy.sd

    clip = comfy.sd.load_clip(
        [os.path.join(WEIGHTS, "clip_l.safetensors"), os.path.join(WEIGHTS, "t5xxl_fp16.safetensors")],
        clip_type=comfy.sd.CLIPType.FLUX,
    )
    # ComfyUI keeps T5 in the checkpoint's F16 even with --fp32-text-enc (its
    # pick_weight_dtype never picks a wider type), so widen it here: the same
    # arithmetic as our F16-storage, fp32-compute path.
    clip.cond_stage_model.to(torch.float32)
    dtypes = {p.dtype for p in clip.cond_stage_model.parameters()}
    assert dtypes == {torch.float32}, dtypes

    tensors, cases = {}, []
    for i, (clip_prompt, t5_prompt, guidance) in enumerate(FLUX_CASES):
        # As in comfy_extras/nodes_flux.py CLIPTextEncodeFlux.
        tokens = clip.tokenize(clip_prompt)
        tokens["t5xxl"] = clip.tokenize(t5_prompt)["t5xxl"]
        [[txt, extra]] = clip.encode_from_tokens_scheduled(tokens, add_dict={"guidance": guidance})
        assert extra["guidance"] == guidance
        tensors["txt.%d" % i] = txt.float()
        tensors["vec.%d" % i] = extra["pooled_output"].float()
        cases.append(
            {
                "clip_l": clip_prompt,
                "t5xxl": t5_prompt,
                "guidance": guidance,
                # ComfyUI's (token, weight) lists, one per chunk.
                "l_tokens": tokens["l"],
                "t5xxl_tokens": tokens["t5xxl"],
            }
        )
        print("case %d: txt %s, vec %s" % (i, tuple(txt.shape), tuple(extra["pooled_output"].shape)))

    path = os.path.join(REPO, "testdata/golden/flux_conditioning.safetensors")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, path, metadata={"cases": json.dumps(cases)})
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens").set_defaults(f=cmd_tokens)
    sub.add_parser("clip").set_defaults(f=cmd_clip)
    t5 = sub.add_parser("t5")
    t5.add_argument("--t5-prompts", type=int, default=2, help="number of MODEL_PROMPTS to run")
    t5.set_defaults(f=cmd_t5)
    sub.add_parser("flux").set_defaults(f=cmd_flux)
    args = p.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
