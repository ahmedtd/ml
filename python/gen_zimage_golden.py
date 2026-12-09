"""Generate reference outputs for the Go Z-Image-Turbo model, from ComfyUI.

Run with ComfyUI's venv:

    ~/project/ComfyUI/venv/bin/python -I python/gen_zimage_golden.py tokens

Subcommands:

  tokens  Token ids from the Qwen tokenizer, and ComfyUI's tokens for Z-Image
          prompts. Small JSON files that are committed to the repo:
          bpe/testdata/qwen_tokens.json and
          models/zimage/testdata/prompt_tokens.json.

  tiny    Small models with random weights, and what ComfyUI's modules compute
          with them in fp32. Committed to the repo, so that the models can be
          tested without their checkpoints: models/qwen3/testdata/tiny.safetensors.

  text    ComfyUI's Z-Image text encoding (fp32 on the CPU) of TEXT_PROMPTS,
          written to testdata/golden/zimage_text.safetensors (gitignored).

Checkpoints are read from $ML_FLUX_DIR (default ~/project/ComfyUI/models), in
ComfyUI's layout.
"""

import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file

COMFY = os.path.expanduser("~/project/ComfyUI")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get("ML_FLUX_DIR", os.path.join(COMFY, "models"))
GOLDEN = os.path.join(REPO, "testdata/golden")

TOKENIZER_PROMPTS = [
    "",
    " ",
    "a photo of a cat",
    "A Photo Of A CAT, 4k, highly detailed!!!",
    "it's they're we've I'm you'll he'd 'tis IT'S THEY'RE x'ſ",
    "Price: $1,299.99 (20% off) -- call 555-0123 #deal @shop",
    "  leading and trailing spaces  ",
    "multiple   spaces  inside\t\t and   ",
    "line\nbreaks\r\n\r\n  and \n \n  indents\n   ",
    "punctuation!\n\n, then... \r\n(more)",
    "\x0b\x0c \x85\x85   x   　　y  ​​z \x1c\x1d",
    "café vs café 각 Å",
    "日本語のテキスト 한국어 русский العربية हिन्दी",
    "一只红色的狐狸在雪地里，电影感光线，高清。标志上写着“你好”",
    "emoji \U0001f600\U0001f389 and \U0001f468‍\U0001f469‍\U0001f467 family",
    "ⅠⅡ ①② ½ ² ﬁ ＡＢＣ ™ ٣٤",
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "a <|endoftext|> b <tool_call></tool_call> <|im_start <| im_end|> <|IM_END|>",
    "x" * 300,
]

# Prompts for ComfyUI's prompt handling: no weights, but "\(" is still "(".
COMFY_PROMPTS = [
    "",
    "a photo of a cat",
    "a (red:1.3) car, ((blue)) sky",
    "\\(escaped\\) \\\\( {curly} {} {0} \\",
    "  spaces and\nnewlines \n",
]


TEXT_PROMPTS = [
    "a photo of a cat",
    "A cyberpunk city at night, neon lights reflecting on rain-soaked streets, a sign that says \"\u4f60\u597d\", highly detailed. "
    * 4,
    "",
]


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    print("wrote", path)


def import_comfy():
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, COMFY)


def write_tensors(path, out):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, path)
    print("wrote", path)
    for k, v in out.items():
        print("  %-16s %s max |v| %.4g" % (k, tuple(v.shape), v.abs().max().item()))


def randomize(module, seed):
    """Gives module random bf16 weights, and returns them. The module computes
    with them in fp32."""
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for k, v in module.state_dict().items():
        # Matrices keep activations near 1; norms are around 1.
        w = torch.randn(v.shape, generator=g)
        w = w / v.shape[-1] ** 0.5 if v.dim() == 2 else 1 + 0.3 * w
        sd[k] = w.to(torch.bfloat16)
    module.load_state_dict({k: v.float() for k, v in sd.items()}, assign=True, strict=True)
    return sd


def tiny_qwen3():
    import comfy.ops
    from comfy.text_encoders.llama import Llama2_, Qwen3_4BConfig

    # Keep in sync with models/qwen3/qwen3_test.go.
    cfg = Qwen3_4BConfig(
        vocab_size=50, hidden_size=24, intermediate_size=40, num_hidden_layers=3, num_attention_heads=6, num_key_value_heads=2
    )
    cfg.head_dim = 8
    model = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=comfy.ops.disable_weight_init)
    out = {"model." + k: v for k, v in randomize(model, 0).items()}
    tokens = torch.randint(0, 50, (1, 11), generator=torch.Generator().manual_seed(1))
    out["tokens"] = tokens[0].to(torch.int32)
    for i in range(3):
        _, h, *_ = model(tokens, intermediate_output=i, final_layer_norm_intermediate=False, dtype=torch.float32)
        out["hidden.%d" % (i + 1)] = h
    write_tensors(os.path.join(REPO, "models/qwen3/testdata/tiny.safetensors"), out)


@torch.no_grad()
def cmd_tiny(args):
    import_comfy()
    tiny_qwen3()


@torch.no_grad()
def cmd_text(args):
    import_comfy()
    import comfy.sd

    clip = comfy.sd.load_clip(
        [os.path.join(MODELS, "text_encoders/qwen_3_4b.safetensors")], clip_type=comfy.sd.CLIPType.LUMINA2
    )
    clip.cond_stage_model.to(torch.float32)
    print(type(clip.cond_stage_model).__mro__[1], type(clip.tokenizer))
    out = {}
    for i, p in enumerate(TEXT_PROMPTS):
        tokens = clip.tokenize(p)
        [[txt, _]] = clip.encode_from_tokens_scheduled(tokens)
        [chunk] = tokens["qwen3_4b"]
        out["tokens.%d" % i] = torch.tensor([t for t, _ in chunk], dtype=torch.int32)
        out["txt.%d" % i] = txt[0].float()
    write_tensors(os.path.join(GOLDEN, "zimage_text.safetensors"), out)


def cmd_tokens(args):
    import_comfy()
    from comfy.text_encoders.z_image import ZImageTokenizer

    tok = ZImageTokenizer()
    hf = tok.qwen3_4b.tokenizer
    write_json(
        os.path.join(REPO, "bpe/testdata/qwen_tokens.json"),
        [{"text": p, "ids": hf(p)["input_ids"]} for p in TOKENIZER_PROMPTS],
    )
    out = []
    for p in COMFY_PROMPTS:
        [chunk] = tok.tokenize_with_weights(p)["qwen3_4b"]
        assert all(w == 1.0 for _, w in chunk)
        out.append({"text": p, "ids": [t for t, _ in chunk]})
    write_json(os.path.join(REPO, "models/zimage/testdata/prompt_tokens.json"), out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens").set_defaults(fn=cmd_tokens)
    sub.add_parser("tiny").set_defaults(fn=cmd_tiny)
    sub.add_parser("text").set_defaults(fn=cmd_text)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
