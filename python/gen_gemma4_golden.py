"""Generate reference outputs for the Go Gemma 4 language model and
tokenizer, from Hugging Face transformers.

Run with ComfyUI's venv:

    ~/project/ComfyUI/venv/bin/python -I python/gen_gemma4_golden.py tokens

Subcommands:

  tokens  Token ids from the Gemma 4 tokenizer for TOKENIZER_PROMPTS, and the
          chat template's text for CHAT_TEMPLATE_CASES. A small JSON file
          committed to the repo: bpe/testdata/gemma_tokens.json.

  tiny    A small model with random bf16 weights, in the 12B model's layout
          (config.json and model.safetensors), and greedy generation from a
          random prompt: the generated tokens, and the logits of each.
          Committed to the repo: models/gemma4/testdata/tiny/.

  layers  The first 6 layers of the real model (5 sliding, 1 global), with
          the final norm and output layer, in fp32 on the CPU: the logits
          after the first 1500 tokens of LAYERS_TEXT, and after each of the 3
          tokens after them. Written to testdata/golden/gemma4_layers.safetensors
          (gitignored).

  chat    The whole model in bf16 on the CPU, with matrices rounded as the
          Go model rounds them, and greedy generation from the chat prompts
          in CHATS: the tokens, and the logits of each. Written to
          testdata/golden/gemma4_chat.safetensors (gitignored). bf16 is
          what fits in memory; the Go model computes in fp32, so they agree
          only loosely.

  vision  The test image, models/gemma4/testdata/shapes.png (committed),
          drawn if it's missing, and a chat with it as the processor and the
          first 6 layers of the real model (with the vision embedder) see
          it, in fp32 on the CPU: the prompt's text and tokens, the
          processor's patches and their positions, the image's embeddings,
          and the logits of the last token and the 3 after it. Written to
          testdata/golden/gemma4_vision.safetensors (gitignored).

The Go model stores matrices in F8_E4M3 with a scale per row, so the
reference runs in fp32 with matrices that went through that rounding (see
fp8_rows), and the bf16 embeddings for the input.

The model is read from $ML_GEMMA4_DIR, by default the Hugging Face cache's
snapshot of google/gemma-4-12B-it.
"""

import argparse
import glob
import json
import os

import torch
from safetensors.torch import save_file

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
        "parameters": {
            "type": "object",
            "properties": {
                "q": {"type": "string"},
                "n": {"type": "integer", "description": "How many results.", "nullable": True},
                "Filters": {
                    "type": "object",
                    "description": "Filters.",
                    "properties": {"lang": {"type": "string"}, "safe": {"type": "boolean"}},
                    "required": ["lang"],
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "ranges": {
                    "type": "array",
                    "description": "Ranges.",
                    "items": {
                        "type": "object",
                        "properties": {"lo": {"type": "number"}, "hi": {"type": "number"}},
                        "required": ["lo"],
                    },
                },
                "extra": {"type": "object"},
            },
            "required": ["q"],
        },
    },
}
NOW_TOOL = {"type": "function", "function": {"name": "now", "description": "The time.", "parameters": {}}}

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
    # Tools, without a system message.
    dict(
        messages=[{"role": "user", "content": "What's the weather in Paris?"}],
        tools=[WEATHER_TOOL, SEARCH_TOOL, NOW_TOOL],
    ),
    # Calls and their results, matched by id, after which the model goes on
    # in the same turn, thinking.
    dict(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Compare Paris and Zürich."},
            {
                "role": "assistant",
                "reasoning_content": "I need both.",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"unit": "celsius", "city": "Zürich"}},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 18}'},
            {"role": "tool", "tool_call_id": "c2", "content": "12 degrees"},
        ],
        tools=[WEATHER_TOOL],
        enable_thinking=True,
    ),
    # The same without thinking, then the answer, with content and a call
    # whose result is matched by name, and the next query.
    dict(
        messages=[
            {"role": "user", "content": "Search for cats."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": {
                                "q": 'cats "and" dogs\n',
                                "n": 3,
                                "Filters": {"b": True, "a": None, "C": [1.5, 1e-05, 100000.0, 1e16, -0.25, 12345678901234567890]},
                            },
                        },
                    }
                ],
            },
            {"role": "tool", "name": "search", "content": "No results."},
            {
                "role": "assistant",
                "content": "Nothing found; trying again.",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "cat"}}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "One result."},
            {"role": "assistant", "content": "Found one."},
            {"role": "user", "content": "Thanks."},
        ],
        tools=[SEARCH_TOOL],
    ),
    # Tool results last, without thinking: no generation prompt.
    dict(
        messages=[
            {"role": "user", "content": "Time?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "now", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "noon"},
        ],
        tools=[NOW_TOOL],
    ),
    # A call without its result yet.
    dict(
        messages=[
            {"role": "user", "content": "Time?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "now", "arguments": {}}}]},
        ],
        tools=[NOW_TOOL],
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
            c["messages"],
            tools=c.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=c.get("enable_thinking", False),
        )
        chats.append({**c, "text": text})
    write_json(os.path.join(REPO, "bpe/testdata/gemma_tokens.json"), {"tokens": tokens, "chats": chats})


def fp8_rows(w):
    """w, a bf16 matrix, as the Go model stores it: each row divided by its
    largest magnitude over 448, rounded to float8_e4m3fn, and multiplied
    back, in fp32."""
    w = w.float()
    s = w.abs().amax(1, keepdim=True) / 448
    s[s == 0] = 1
    return (w / s).to(torch.float8_e4m3fn).float() * s


def fp8_reference(sd):
    """The fp32 weights of the reference for a checkpoint's text model,
    named as in Gemma4UnifiedForCausalLM, with an untied lm_head."""
    p = "model.language_model."
    out = {}
    for k, v in sd.items():
        if not k.startswith(p):
            continue
        name = "model." + k[len(p) :]
        out[name] = fp8_rows(v) if v.dim() == 2 and "embed_tokens" not in k else v.float()
    out["lm_head.weight"] = fp8_rows(sd[p + "embed_tokens.weight"])
    return out


def write_tensors(path, out):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, path)
    print("wrote", path)


def greedy(model, tokens, steps):
    """Greedy generation, rerunning the whole sequence at each step: the
    tokens, and the logits that chose each."""
    seq, gen, logits = list(tokens), [], []
    with torch.no_grad():
        for _ in range(steps):
            out = model(torch.tensor([seq]), use_cache=False).logits[0, -1].float()
            logits.append(out)
            gen.append(int(out.argmax()))
            seq.append(gen[-1])
    return torch.tensor(gen, dtype=torch.int32), torch.stack(logits)


# The tiny model's text_config. Keep in sync with models/gemma4/gemma4_test.go.
TINY = dict(
    vocab_size=96,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=5,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    global_head_dim=16,
    num_global_key_value_heads=1,
    layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    sliding_window=6,
    rope_parameters={
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.5, "rope_theta": 1000000.0},
    },
    attention_k_eq_v=True,
    final_logit_softcapping=30.0,
    hidden_activation="gelu_pytorch_tanh",
    rms_norm_eps=1e-6,
    hidden_size_per_layer_input=0,
    num_kv_shared_layers=0,
    enable_moe_block=False,
    tie_word_embeddings=True,
)


def cmd_tiny(args):
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

    cfg = Gemma4UnifiedTextConfig(**{k: v for k, v in TINY.items() if k not in ("hidden_size_per_layer_input", "enable_moe_block")})
    cfg.tie_word_embeddings = False
    cfg._attn_implementation = "eager"
    model = Gemma4UnifiedForCausalLM(cfg).float().eval()
    g = torch.Generator().manual_seed(4)
    sd = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue
        w = torch.randn(v.shape, generator=g)
        if v.dim() == 2:
            # Matrices keep activations near 1; the embeddings, which are also
            # the output layer, are scaled by sqrt(width) on the way in.
            w = w / v.shape[-1] ** 0.5 if "embed" not in k else w * 0.3
        elif "layer_scalar" in k:
            w = 0.5 + 0.5 * torch.rand(v.shape, generator=g)
        else:
            w = 1 + 0.3 * w
        sd["model.language_model." + k[len("model.") :]] = w.to(torch.bfloat16)
    missing, unexpected = model.load_state_dict(fp8_reference(sd), strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    tokens = torch.randint(0, cfg.vocab_size, (17,), generator=g).tolist()
    gen, logits = greedy(model, tokens, 12)

    d = os.path.join(REPO, "models/gemma4/testdata/tiny")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"model_type": "gemma4_unified", "text_config": TINY}, f, indent=1)
        f.write("\n")
    write_tensors(os.path.join(d, "model.safetensors"), sd)
    write_tensors(
        os.path.join(d, "golden.safetensors"),
        {"tokens": torch.tensor(tokens, dtype=torch.int32), "generated": gen, "logits": logits},
    )


# LAYERS_TEXT is the model's README, which is long enough, and real text.
LAYERS_PROMPT, LAYERS_EXTRA, LAYERS = 1500, 3, 6


def cmd_layers(args):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

    d = model_dir()
    with open(os.path.join(d, "config.json")) as f:
        text = json.load(f)["text_config"]
    text["num_hidden_layers"] = LAYERS
    text["layer_types"] = text["layer_types"][:LAYERS]
    for k in ("model_type", "vocab_size_per_layer_input", "hidden_size_per_layer_input", "enable_moe_block",
              "num_experts", "top_k_experts", "moe_intermediate_size"):
        text.pop(k, None)
    cfg = Gemma4UnifiedTextConfig(**text)
    cfg.tie_word_embeddings = False
    cfg._attn_implementation = "eager"
    model = Gemma4UnifiedForCausalLM(cfg).float().eval()

    p = "model.language_model."
    sd = {}
    with safe_open(os.path.join(d, "model.safetensors"), "pt") as f:
        for k in f.keys():
            if not k.startswith(p):
                continue
            rest = k[len(p) :]
            if rest.startswith("layers.") and int(rest.split(".")[1]) >= LAYERS:
                continue
            sd[k] = f.get_tensor(k)
    missing, unexpected = model.load_state_dict(fp8_reference(sd), strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    del sd

    tok = AutoTokenizer.from_pretrained(d)
    with open(os.path.join(d, "README.md")) as f:
        ids = [2] + tok(f.read(), add_special_tokens=False)["input_ids"]
    n = LAYERS_PROMPT + LAYERS_EXTRA
    assert len(ids) >= n, len(ids)
    ids = ids[:n]
    with torch.no_grad():
        logits = model(torch.tensor([ids]), use_cache=False, logits_to_keep=LAYERS_EXTRA + 1).logits[0].float()
    write_tensors(
        os.path.join(GOLDEN, "gemma4_layers.safetensors"),
        {"tokens": torch.tensor(ids, dtype=torch.int32), "logits": logits},
    )


# Chat prompts, as Gemma's chat template writes them, and how many tokens to
# generate from each.
CHATS = [
    ("<bos><|turn>user\nWhat is the capital of France? Answer in one sentence.<turn|>\n"
     "<|turn>model\n<|channel>thought\n<channel|>", 16),
    ("<bos><|turn>system\nYou are a helpful assistant.<turn|>\n"
     "<|turn>user\nWrite a haiku about rain on a tin roof.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", 24),
]


def cmd_chat(args):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

    d = model_dir()
    with open(os.path.join(d, "config.json")) as f:
        text = json.load(f)["text_config"]
    for k in ("model_type", "vocab_size_per_layer_input", "hidden_size_per_layer_input", "enable_moe_block",
              "num_experts", "top_k_experts", "moe_intermediate_size"):
        text.pop(k, None)
    cfg = Gemma4UnifiedTextConfig(**text)
    cfg.tie_word_embeddings = False
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Gemma4UnifiedForCausalLM(cfg)
    p = "model.language_model."
    sd = {}
    with safe_open(os.path.join(d, "model.safetensors"), "pt") as f:
        for k in f.keys():
            if not k.startswith(p):
                continue
            v = f.get_tensor(k)
            name = "model." + k[len(p) :]
            if v.dim() == 2 and "embed_tokens" not in k:
                v = fp8_rows(v)
            sd[name] = v.to(torch.bfloat16)
            if "embed_tokens" in k:
                sd["lm_head.weight"] = fp8_rows(v).to(torch.bfloat16)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    del sd
    # The buffers that aren't in the checkpoint are still on the meta device:
    # make them again, for real.
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextRotaryEmbedding

    model.model.rotary_emb = Gemma4UnifiedTextRotaryEmbedding(cfg)
    model.model.embed_tokens.embed_scale = torch.tensor(cfg.hidden_size**0.5)
    meta = [n for n, b in model.named_buffers() if b.is_meta] + [n for n, q in model.named_parameters() if q.is_meta]
    assert not meta, meta
    model.eval()

    tok = AutoTokenizer.from_pretrained(d)
    out = {}
    for i, (prompt, steps) in enumerate(CHATS):
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        seq, gen, logits = list(ids), [], []
        with torch.no_grad():
            past = None
            x = torch.tensor([seq])
            for _ in range(steps):
                o = model(x, past_key_values=past, use_cache=True)
                past = o.past_key_values
                l = o.logits[0, -1].float()
                logits.append(l)
                gen.append(int(l.argmax()))
                x = torch.tensor([[gen[-1]]])
        print(repr(tok.decode(gen)))
        out[f"prompt{i}"] = torch.tensor(ids, dtype=torch.int32)
        out[f"generated{i}"] = torch.tensor(gen, dtype=torch.int32)
        out[f"logits{i}"] = torch.stack(logits)
    write_tensors(os.path.join(GOLDEN, "gemma4_chat.safetensors"), out)


VISION_QUESTION = "What shapes are in this picture, and what colors are they?"
VISION_ANSWER = "There is a red circle"  # tokens run after the prompt, as LAYERS_EXTRA are


def shapes_image():
    """The test image, drawn if it's missing: shapes on a gradient, 1000x700,
    which the processor shrinks a little, to 280 patches."""
    path = os.path.join(REPO, "models/gemma4/testdata/shapes.png")
    if not os.path.exists(path):
        from PIL import Image, ImageDraw

        w, h = 1000, 700
        img = Image.new("RGB", (w, h))
        px = img.load()
        for y in range(h):
            for x in range(w):
                px[x, y] = (40 + x * 60 // w, 90 + y * 80 // h, 200)
        d = ImageDraw.Draw(img)
        d.ellipse((120, 160, 420, 460), fill=(220, 30, 30))
        d.rectangle((560, 120, 860, 420), fill=(250, 210, 40))
        d.polygon([(300, 640), (500, 480), (700, 640)], fill=(30, 160, 60))
        img.save(path, optimize=True)
        print("wrote", path)
    return path


def cmd_vision(args):
    from PIL import Image
    from safetensors import safe_open
    from transformers import AutoProcessor
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForConditionalGeneration

    d = model_dir()
    image = Image.open(shapes_image()).convert("RGB")
    proc = AutoProcessor.from_pretrained(d)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VISION_QUESTION}]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[[image]], return_tensors="pt")
    answer = proc.tokenizer(VISION_ANSWER, add_special_tokens=False)["input_ids"]
    ids = inputs["input_ids"][0].tolist() + answer[:LAYERS_EXTRA]
    types = torch.cat([inputs["mm_token_type_ids"], torch.zeros(1, LAYERS_EXTRA, dtype=torch.long)], 1)

    cfg = Gemma4UnifiedConfig.from_pretrained(d)
    t = cfg.text_config
    t.num_hidden_layers = LAYERS
    t.layer_types = t.layer_types[:LAYERS]
    t._attn_implementation = "eager"
    cfg.tie_word_embeddings = False
    model = Gemma4UnifiedForConditionalGeneration(cfg).float().eval()

    sd, text_sd = {}, {}
    p = "model.language_model."
    with safe_open(os.path.join(d, "model.safetensors"), "pt") as f:
        for k in f.keys():
            if k.startswith(p):
                rest = k[len(p) :]
                if rest.startswith("layers.") and int(rest.split(".")[1]) >= LAYERS:
                    continue
                text_sd[k] = f.get_tensor(k)
            else:
                # As from_pretrained renames them.
                name = k.replace("model.vision_embedder.", "model.embed_vision.").replace(
                    "model.embed_vision.embedding_projection", "model.embed_vision.multimodal_embedder.embedding_projection")
                sd[name] = f.get_tensor(k).float()
    for k, v in fp8_reference(text_sd).items():
        sd[p + k[len("model.") :] if k.startswith("model.") else k] = v
    del text_sd
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    del sd

    n = int((inputs["image_position_ids"][0] != -1).all(-1).sum())
    with torch.no_grad():
        features = model.model.get_image_features(inputs["pixel_values"], inputs["image_position_ids"]).pooler_output[0]
        out = model(
            input_ids=torch.tensor([ids]),
            pixel_values=inputs["pixel_values"],
            image_position_ids=inputs["image_position_ids"],
            mm_token_type_ids=types,
            use_cache=False,
            logits_to_keep=LAYERS_EXTRA + 1,
        )
    write_tensors(
        os.path.join(GOLDEN, "gemma4_vision.safetensors"),
        {
            "text": torch.tensor(list(text.encode()), dtype=torch.int32),
            "tokens": torch.tensor(ids, dtype=torch.int32),
            "pixels": inputs["pixel_values"][0, :n].float().contiguous(),
            "positions": inputs["image_position_ids"][0, :n].to(torch.int32).contiguous(),
            "embeddings": features.float().contiguous(),
            "logits": out.logits[0].float(),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens").set_defaults(fn=cmd_tokens)
    sub.add_parser("tiny").set_defaults(fn=cmd_tiny)
    sub.add_parser("layers").set_defaults(fn=cmd_layers)
    sub.add_parser("chat").set_defaults(fn=cmd_chat)
    sub.add_parser("vision").set_defaults(fn=cmd_vision)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
