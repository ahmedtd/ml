"""Generate reference outputs for the Go Z-Image-Turbo model, from ComfyUI.

Run with ComfyUI's venv:

    ~/project/ComfyUI/venv/bin/python -I python/gen_zimage_golden.py tokens

Subcommands:

  tokens  Token ids from the Qwen tokenizer, and ComfyUI's tokens for Z-Image
          prompts. Small JSON files that are committed to the repo:
          bpe/testdata/qwen_tokens.json and
          models/zimage/testdata/prompt_tokens.json.
"""

import argparse
import json
import os
import sys

COMFY = os.path.expanduser("~/project/ComfyUI")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    print("wrote", path)


def import_comfy():
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, COMFY)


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
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
