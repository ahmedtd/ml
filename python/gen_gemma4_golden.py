"""Generate reference outputs for the Go Gemma 4 language model and
tokenizer, from Hugging Face transformers.

Run with ComfyUI's venv:

    ~/project/ComfyUI/venv/bin/python -I python/gen_gemma4_golden.py tokens

Subcommands:

  tokens  Token ids from the Gemma 4 tokenizer for TOKENIZER_PROMPTS, and the
          chat template's text for CHAT_TEMPLATE_CASES. A small JSON file
          committed to the repo: bpe/testdata/gemma_tokens.json.

The model is read from $ML_GEMMA4_DIR, by default the Hugging Face cache's
snapshot of google/gemma-4-12B-it.
"""

import argparse
import glob
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(REPO, "testdata/golden")


def model_dir():
    d = os.environ.get("ML_GEMMA4_DIR")
    if d:
        return d
    pattern = os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/*")
    [d] = glob.glob(pattern)
    return d


TOKENIZER_PROMPTS = [
    "",
    "Hello",
    "hello world",
    " leading and trailing spaces  ",
    "multiple   spaces\tand\ttabs\n\nand newlines\r\n",
    "What is the capital of France? Answer in one sentence.",
    "naïve café résumé — “quotes” and ‘apostrophes’…",
    "日本語のテキストと中文文本，还有한국어.",
    "Emoji: 🎉👨‍👩‍👧 🤖🦜 and rare symbols: 𓀀𓁿 ꙮ \U0010fffd \x00\x01\x7f",
    "Numbers 1234567890 3.14159 -42 1e-9 0xDEADBEEF 2026-12-09",
    "def fib(n):\n    if n < 2:\n        return n\n    return fib(n-1) + fib(n-2)\n",
    "<|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
    "<bos><eos><pad><|image|><|image><|audio|><|\"|>x<|tool_call>call:f{}<tool_call|>",
    "not special: <turn> <|turn <unused0> <0x41>",
    "▁ already has the marker ▁▁",
    " ".join(["The quick brown fox jumps over the lazy dog."] * 30),
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" * 4,
    "\n" * 40 + " " * 40 + "\t" * 40,
]

CHAT_TEMPLATE_CASES = [
    dict(messages=[{"role": "user", "content": "What is the capital of France?"}]),
    dict(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "  Write a haiku about rain.  "},
            {"role": "assistant", "content": "Rain on the tin roof"},
            {"role": "user", "content": "Another?"},
        ]
    ),
    dict(messages=[{"role": "user", "content": "Think about it."}], enable_thinking=True),
    dict(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<|channel>thought\nGreet back.<channel|>Hello!"},
            {"role": "user", "content": "Bye"},
        ],
        enable_thinking=True,
    ),
]


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", path)


def cmd_tokens(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir())
    tokens = []
    for p in TOKENIZER_PROMPTS:
        ids = tok(p, add_special_tokens=False)["input_ids"]
        assert tok(p)["input_ids"] == ids, "the tokenizer adds tokens itself"
        tokens.append({"text": p, "ids": ids})
    chats = []
    for c in CHAT_TEMPLATE_CASES:
        text = tok.apply_chat_template(
            c["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=c.get("enable_thinking", False)
        )
        chats.append({**c, "text": text})
    write_json(os.path.join(REPO, "bpe/testdata/gemma_tokens.json"), {"tokens": tokens, "chats": chats})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens").set_defaults(fn=cmd_tokens)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
