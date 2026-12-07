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


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path)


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens").set_defaults(f=cmd_tokens)
    sub.add_parser("clip").set_defaults(f=cmd_clip)
    t5 = sub.add_parser("t5")
    t5.add_argument("--t5-prompts", type=int, default=2, help="number of MODEL_PROMPTS to run")
    t5.set_defaults(f=cmd_t5)
    args = p.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
