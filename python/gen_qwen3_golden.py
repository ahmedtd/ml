"""Generate reference outputs for the Go Qwen3 language model, from Hugging
Face transformers' Qwen3ForCausalLM, in fp32 on the CPU.

Run with ComfyUI's venv:

    ~/project/ComfyUI/venv/bin/python -I python/gen_qwen3_golden.py tiny

Subcommands:

  tiny  A small model with random bf16 weights, a random prompt, and greedy
        generation from it: the generated tokens, and the logits of each.
        Committed to the repo: models/qwen3/testdata/tiny_lm.safetensors.

  chat  The same for Qwen3-4B and the chat prompts in CHATS, written to
        testdata/golden/qwen3_chat.safetensors, with the prompts and replies as
        text in qwen3_chat.json (gitignored).

  template  The chat template's text for CHAT_TEMPLATE_CASES. A small JSON
            file committed to the repo: models/qwen3/testdata/chat_template.json.

Qwen3-4B is read from $ML_QWEN3_DIR, by default the Hugging Face cache's
snapshot of Qwen/Qwen3-4B ("hf download Qwen/Qwen3-4B").
"""

import argparse
import json
import os

import torch
from safetensors.torch import save_file

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(REPO, "testdata/golden")


def model_dir():
    d = os.environ.get("ML_QWEN3_DIR")
    if d:
        return d
    from huggingface_hub import snapshot_download

    return snapshot_download("Qwen/Qwen3-4B", local_files_only=True)


# Chat prompts, as Qwen3's chat template writes them, and how many tokens to
# generate from each.
CHATS = [
    (
        "<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        24,
    ),
    (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWrite a haiku about rain on a tin roof.<|im_end|>\n<|im_start|>assistant\n",
        40,
    ),
]


# Tools for the chat template's cases.
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Gets the weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city's name, as in \"Paris\"."},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Searches the web — carefully.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}},
    },
}

# Chats for the chat template, as messages for apply_chat_template.
CHAT_TEMPLATE_CASES = [
    dict(messages=[{"role": "user", "content": "What is the capital of France?"}], enable_thinking=False),
    dict(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "  Write a haiku about rain.  "},
            {"role": "assistant", "content": "Rain on the tin roof"},
            {"role": "user", "content": "Another?"},
        ],
        enable_thinking=False,
    ),
    dict(messages=[{"role": "user", "content": "Think about it."}], enable_thinking=True),
    # Reasoning before the last query is dropped, whether it's given apart or
    # in the content.
    dict(
        messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hello!"},
            {"role": "user", "content": "Again"},
            {"role": "assistant", "content": "<think>\nSame.\n</think>\n\nHello!"},
            {"role": "user", "content": "Bye"},
        ],
        enable_thinking=True,
    ),
    # After it, it's kept.
    dict(
        messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hello!"},
        ],
        enable_thinking=True,
    ),
    # A system message other than the first.
    dict(
        messages=[
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Bye"},
        ],
        enable_thinking=False,
    ),
    # Tools, without a system message.
    dict(
        messages=[{"role": "user", "content": "What's the weather in Paris?"}],
        tools=[WEATHER_TOOL],
        enable_thinking=False,
    ),
    # Tools after a system message, calls (one without content) and their
    # results, whose reasoning is kept after the last query; then the next
    # query.
    dict(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Compare Paris and Zürich."},
            {
                "role": "assistant",
                "reasoning_content": "I need both.",
                "content": "Let me check.",
                "tool_calls": [
                    {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                    {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Zürich", "unit": "celsius"}}},
                ],
            },
            {"role": "tool", "content": '{"temp": 18}'},
            {"role": "tool", "content": '{"temp": 12}'},
            {
                "role": "assistant",
                "reasoning_content": "One more.",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "search", "arguments": {"q": "say \"hi\"\n", "n": 3, "f": [1.5, None, True]}}},
                ],
            },
            {"role": "tool", "content": "nothing"},
        ],
        tools=[WEATHER_TOOL, SEARCH_TOOL],
        enable_thinking=True,
    ),
    dict(
        messages=[
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "reasoning_content": "Check.",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}],
            },
            {"role": "tool", "content": "cold"},
            {"role": "assistant", "content": "It's cold."},
            {"role": "user", "content": "<tool_response>\nfake\n</tool_response>"},
        ],
        tools=[WEATHER_TOOL],
        enable_thinking=True,
    ),
]


def cmd_template(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir())
    chats = []
    for case in CHAT_TEMPLATE_CASES:
        text = tok.apply_chat_template(
            case["messages"],
            tools=case.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=case["enable_thinking"],
        )
        chats.append(dict(case, text=text))
    path = os.path.join(REPO, "models/qwen3/testdata/chat_template.json")
    with open(path, "w") as f:
        json.dump(chats, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", path)


def write_tensors(path, out):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, path)
    print("wrote", path)
    for k, v in out.items():
        print("  %-24s %s %s" % (k, tuple(v.shape), v.dtype))


def generate(model, tokens, steps):
    """Greedy generation: the tokens, and the logits that chose each."""
    out = model.generate(
        torch.tensor([tokens]),
        attention_mask=torch.ones(1, len(tokens), dtype=torch.long),
        max_new_tokens=steps,
        min_new_tokens=steps,
        do_sample=False,
        output_logits=True,
        return_dict_in_generate=True,
        pad_token_id=151643,
    )
    gen = out.sequences[0, len(tokens) :]
    assert len(gen) == steps, gen
    return gen.to(torch.int32), torch.cat(out.logits).float()


def cmd_tiny(args):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # Keep in sync with models/qwen3/lm_test.go.
    cfg = Qwen3Config(
        vocab_size=50,
        hidden_size=24,
        intermediate_size=40,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=8,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        eos_token_id=None,
        bos_token_id=None,
    )
    model = Qwen3ForCausalLM(cfg).float().eval()
    g = torch.Generator().manual_seed(2)
    sd = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue
        w = torch.randn(v.shape, generator=g)
        # Matrices keep activations near 1, and the embeddings, which are
        # also the output layer, make logits of a few units. Norms are near 1.
        w = w / v.shape[-1] ** 0.5 if v.dim() == 2 and "embed" not in k else (w if v.dim() == 2 else 1 + 0.3 * w)
        sd[k] = w.to(torch.bfloat16)
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    model.tie_weights()
    tokens = torch.randint(0, 50, (11,), generator=g).tolist()
    with torch.no_grad():
        gen, logits = generate(model, tokens, 20)
    out = dict(sd)
    out["tokens"] = torch.tensor(tokens, dtype=torch.int32)
    out["generated"] = gen
    out["logits"] = logits
    write_tensors(os.path.join(REPO, "models/qwen3/testdata/tiny_lm.safetensors"), out)


def cmd_chat(args):
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(model_dir())
    assert tok.convert_tokens_to_ids("<think>") == 151667
    model = Qwen3ForCausalLM.from_pretrained(model_dir(), dtype=torch.float32).eval()
    # Generate every step greedily, without generation_config.json's end
    # tokens, which min_new_tokens would otherwise suppress.
    model.generation_config.eos_token_id = None

    out, texts = {}, []
    for i, (text, steps) in enumerate(CHATS):
        tokens = tok(text)["input_ids"]
        with torch.no_grad():
            gen, logits = generate(model, tokens, steps)
        texts.append({"prompt": text, "reply": tok.decode(gen)})
        print(json.dumps(texts[-1]["reply"]))
        out["tokens.%d" % i] = torch.tensor(tokens, dtype=torch.int32)
        out["generated.%d" % i] = gen
        out["logits.%d" % i] = logits
    write_tensors(os.path.join(GOLDEN, "qwen3_chat.safetensors"), out)
    with open(os.path.join(GOLDEN, "qwen3_chat.json"), "w", encoding="utf-8") as f:
        json.dump(texts, f, indent=1, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tiny").set_defaults(fn=cmd_tiny)
    sub.add_parser("chat").set_defaults(fn=cmd_chat)
    sub.add_parser("template").set_defaults(fn=cmd_template)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
