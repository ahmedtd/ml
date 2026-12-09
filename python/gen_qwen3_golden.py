"""Generate reference outputs for the Go Qwen3 language model, from Hugging
Face transformers' Qwen3ForCausalLM, in fp32 on the CPU.

Run with ComfyUI's venv:

    ~/project/ComfyUI/venv/bin/python -I python/gen_qwen3_golden.py tiny

Subcommands:

  tiny  A small model with random bf16 weights, a random prompt, and greedy
        generation from it: the generated tokens, and the logits of each.
        Committed to the repo: models/qwen3/testdata/tiny_lm.safetensors.

  chat  The same for Qwen3-4B (text_encoders/qwen_3_4b.safetensors) and the
        chat prompts in CHATS, written to testdata/golden/qwen3_chat.safetensors,
        with the prompts and replies as text in qwen3_chat.json (gitignored).

Checkpoints are read from $ML_FLUX_DIR (default ~/project/ComfyUI/models), in
ComfyUI's layout.
"""

import argparse
import json
import os

import torch
from safetensors.torch import load_file, save_file

COMFY = os.path.expanduser("~/project/ComfyUI")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get("ML_FLUX_DIR", os.path.join(COMFY, "models"))
GOLDEN = os.path.join(REPO, "testdata/golden")
TOKENIZER = os.path.join(COMFY, "comfy/text_encoders/qwen25_tokenizer")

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
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    # The tokenizer that ComfyUI uses for Qwen3, with its added tokens.
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    assert tok.convert_tokens_to_ids("<think>") == 151667

    cfg = Qwen3Config(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        max_position_embeddings=40960,
        tie_word_embeddings=True,
        eos_token_id=None,
    )
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    sd = load_file(os.path.join(MODELS, "text_encoders/qwen_3_4b.safetensors"))
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False, assign=True)
    del sd
    model.tie_weights()
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg)  # its buffers were on the meta device
    model.eval()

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
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
