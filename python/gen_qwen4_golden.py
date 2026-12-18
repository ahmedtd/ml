"""Generate reference outputs for the Go Qwen4 model (package qwen4).

The reference is transformers' qwen4_exp (Qwen4ExpTextModel), which Qwen4's
checkpoints (model_type qwen4_moe) run on. Run with ComfyUI's venv, which has
torch and transformers:

    ~/project/ComfyUI/venv/bin/python -I python/gen_qwen4_golden.py tiny
    ~/project/ComfyUI/venv/bin/python -I python/gen_qwen4_golden.py real

Subcommands:

  tiny  A small model with random weights, in the checkpoint's format (BF16,
        with FP8 experts and n-gram table), and what the reference computes
        with it in fp32: each layer's output, the final mixer's and the
        logits. Committed: models/qwen4/testdata/tiny.safetensors. Its
        indexer budget is small enough that QSA's selection matters.

  real  Qwen/Qwen4-35B-A3B-FP8 (from the Hugging Face cache, or
        $ML_QWEN4_DIR) on a short prompt, in fp32 on the CPU, loading each
        layer just before it runs: each layer's output, the final mixer's
        and the logits. Writes testdata/golden/qwen4_real.safetensors
        (gitignored). About 20 GB of RAM; --layers N runs only the first N
        layers (then the mixer and head). --float64 computes in float64
        instead, writing qwen4_real_f64.safetensors (still float32): it tells
        rounding error from mistakes, as when an expert's routing is a near
        tie that float32 rounding can flip.

  tokens  Qwen4's tokenizer (tokenizer-compat/tokenizer.json, with HF
        tokenizers) on tricky text. Committed:
        models/qwen4/testdata/tokens.json.

  chat  Chats rendered by Qwen4's chat encoding (encoding_qwen4.py, from the
        release). Committed: models/qwen4/testdata/chat.json.

The n-gram table is 160M rows; rather than materialize it (82 GB in fp32),
its rows are gathered from the checkpoint's shards as the hash picks them.
"""

import argparse
import glob
import json
import math
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GOLDEN = os.path.join(ROOT, "testdata", "golden")
TESTDATA = os.path.join(ROOT, "models", "qwen4", "testdata")
PREFIX = "model.language_model."
DTYPE = torch.float32  # what cmd_real computes in

# The real prompt: text, an end of text (which resets the n-gram hash's
# context), then a chat turn.
REAL_PROMPT = (
    "The quick brown fox jumps over the lazy dog.<|endoftext|>"
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
)


def q4():
    from transformers.models.qwen4_exp import modeling_qwen4_exp

    return modeling_qwen4_exp


def fp8_blocks(w):
    """Quantizes w (rows, cols) to F8_E4M3 with a scale for each 128x128
    block, as Qwen4's checkpoints are: returns the values, the scales
    (weight_scale_inv, which multiplies) and what they dequantize to."""
    rows, cols = w.shape
    br, bc = math.ceil(rows / 128), math.ceil(cols / 128)
    padded = torch.zeros(br * 128, bc * 128)
    padded[:rows, :cols] = w
    blocks = padded.view(br, 128, bc, 128)
    scale = blocks.abs().amax(dim=(1, 3)) / 448
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    deq = (q.float() * scale[:, None, :, None]).view(br * 128, bc * 128)[:rows, :cols]
    return q.view(br * 128, bc * 128)[:rows, :cols].contiguous(), scale.float(), deq


def dequant_fp8(q, scale):
    rows, cols = q.shape
    s = scale.float().repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
    return q.float() * s


def cmd_tiny(args):
    m = q4()
    from transformers import Qwen4ExpTextConfig

    gen = torch.Generator().manual_seed(0)
    cfg = Qwen4ExpTextConfig(
        vocab_size=320, hidden_size=128, num_hidden_layers=5,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        hc_count=4, hc_lowrank=24,
        ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=500, make_ngram_vocab_size_divisible_by=128, split_ngram_parts=4,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=4, indexer_compress_ratio=2,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=256, shared_expert_intermediate_size=48,
        output_gate_type="sigmoid", hidden_act="silu", rms_norm_eps=1e-6, eos_token_id=7,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )
    cfg._attn_implementation = "eager"
    model = m.Qwen4ExpForCausalLM(cfg).eval()
    lm = model.model

    # Random weights of a sensible size: matrices scaled by their fan-in,
    # norms' weights (stored as their difference from 1) around 0.
    sd = {}
    for name, p in model.named_parameters():
        if p.dim() >= 2 and "conv1d" not in name and "ngram_embedding" not in name and "embed_tokens" not in name:
            fan_in = p.shape[-1]
            v = torch.randn(p.shape, generator=gen) / math.sqrt(fan_in)
        elif name.endswith("A_log"):
            v = torch.rand(p.shape, generator=gen) * 2 - 1
        else:
            v = torch.randn(p.shape, generator=gen) * (0.3 if p.dim() == 1 else 0.5)
        sd[name] = v

    out = {}  # the checkpoint, in Qwen4's names and formats
    for name, v in sd.items():
        p = dict(model.named_parameters())[name]
        if name.endswith("experts.gate_up_proj"):
            base = PREFIX + name[len("model."):-len("gate_up_proj")]
            I = cfg.moe_intermediate_size
            deq = torch.empty_like(v)
            for e in range(v.shape[0]):
                for part, rows in (("gate_proj", slice(0, I)), ("up_proj", slice(I, 2 * I))):
                    q, s, d = fp8_blocks(v[e, rows])
                    out[f"{base}{e}.{part}.weight"] = q
                    out[f"{base}{e}.{part}.weight_scale_inv"] = s
                    deq[e, rows] = d
            p.data = deq
        elif name.endswith("experts.down_proj"):
            base = PREFIX + name[len("model."):-len("down_proj")]
            deq = torch.empty_like(v)
            for e in range(v.shape[0]):
                q, s, d = fp8_blocks(v[e])
                out[f"{base}{e}.down_proj.weight"] = q
                out[f"{base}{e}.down_proj.weight_scale_inv"] = s
                deq[e] = d
            p.data = deq
        elif name.endswith("ngram_embedding.weight"):
            # One scale for the whole table, as the checkpoint has.
            scale = (v.abs().max() / 448).to(torch.bfloat16).float()
            q = (v / scale).to(torch.float8_e4m3fn)
            p.data = q.float() * scale
            base = PREFIX + name[len("model."):-len(".weight")]
            for i, shard in enumerate(torch.chunk(q, cfg.split_ngram_parts, dim=0)):
                out[f"{base}.shard_{i}.weight"] = shard.contiguous()
            out[f"{base}.weight_scale"] = scale.to(torch.bfloat16).reshape(1)
        else:
            b = v.to(torch.bfloat16)
            p.data = b.float()
            key = "lm_head.weight" if name == "lm_head.weight" else PREFIX + name[len("model."):]
            out[key] = b
    for name, b in model.named_buffers():
        if "ple_embedding" in name:
            out[PREFIX + name[len("model."):]] = b.clone()

    n = 20
    ids = torch.randint(0, cfg.vocab_size, (1, n), generator=gen)
    ids[0, 8] = 7  # an end of text, which resets the n-gram context
    ids[0, 9] = 7  # twice in a row
    traces = {}
    for i, layer in enumerate(lm.layers):
        layer.register_forward_hook(lambda mod, inp, o, i=i: traces.__setitem__(f"layers.{i}", o[0]))
    with torch.no_grad():
        res = model(input_ids=ids, use_cache=False, output_hidden_states=False)
        hidden = lm(input_ids=ids, use_cache=False).last_hidden_state[0]
    out.update({f"trace.{k}": v.contiguous() for k, v in traces.items()})
    out["out"] = hidden.contiguous()
    out["logits"] = res.logits[0].contiguous()
    out["input_ids"] = ids[0].to(torch.int32)

    # The same tokens run as a prompt then one token at a time with a
    # cache, to check that the reference's own incremental results agree.
    from transformers import DynamicCache

    with torch.no_grad():
        cache = DynamicCache(config=cfg)
        steps = [model(input_ids=ids[:, :11], past_key_values=cache, use_cache=True).logits[0]]
        for t in range(11, n):
            steps.append(model(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True).logits[0])
    incr = torch.cat(steps)
    print("incremental vs full logits, max |diff|:", (incr - out["logits"]).abs().max().item(), file=sys.stderr)

    os.makedirs(TESTDATA, exist_ok=True)
    path = os.path.join(TESTDATA, "tiny.safetensors")
    save_file(out, path, metadata={"config": cfg.to_json_string()})
    print("wrote", path)


def real_dir():
    d = os.environ.get("ML_QWEN4_DIR")
    if d:
        return d
    snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*"))
    if not snaps:
        sys.exit("no Qwen4-35B-A3B-FP8 in the Hugging Face cache; set $ML_QWEN4_DIR")
    return snaps[0]


def compute_in_float64():
    """Makes the reference's casts of float64 tensors to float32 (in its
    norms, softmaxes and DeltaNet) leave them float64."""
    to, flt, softmax = torch.Tensor.to, torch.Tensor.float, torch.nn.functional.softmax

    def keep_to(self, *a, **k):
        want = k.get("dtype", a[0] if a and isinstance(a[0], torch.dtype) else None)
        if self.dtype == torch.float64 and want == torch.float32:
            return self
        return to(self, *a, **k)

    def keep_float(self, *a, **k):
        return self if self.dtype == torch.float64 else flt(self, *a, **k)

    def keep_softmax(x, *a, dtype=None, **k):
        if x.dtype == torch.float64:
            dtype = None
        return softmax(x, *a, dtype=dtype, **k)

    torch.Tensor.to, torch.Tensor.float = keep_to, keep_float
    torch.nn.functional.softmax = keep_softmax


class LazyRows(torch.nn.Module):
    """The n-gram table, as an nn.Embedding gathering its rows from the
    checkpoint's FP8 shards when they're asked for."""

    def __init__(self, tensor, base, parts, scale):
        super().__init__()
        self.tensor, self.base, self.parts, self.scale = tensor, base, parts, scale
        self.rows = None  # in each shard
        # The reference asks for weight.device; a plain attribute, so that
        # moving the layer doesn't touch it.
        self.weight = torch.zeros(0)

    def forward(self, ids):
        if self.rows is None:
            self.rows = self.tensor.shape(f"{self.base}.shard_0.weight")[0]
        flat = ids.reshape(-1).tolist()
        got = {}
        for r in set(flat):
            shard, local = divmod(r, self.rows)
            got[r] = self.tensor.row(f"{self.base}.shard_{shard}.weight", local).float() * self.scale
        return torch.stack([got[r] for r in flat]).reshape(*ids.shape, -1).to(DTYPE)


class Checkpoint:
    def __init__(self, d):
        self.d = d
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            self.where = json.load(f)["weight_map"]
        self.files = {}

    def file(self, name):
        fname = self.where[name]
        if fname not in self.files:
            self.files[fname] = safe_open(os.path.join(self.d, fname), "pt")
        return self.files[fname]

    def __call__(self, name):
        return self.file(name).get_tensor(name)

    def shape(self, name):
        return self.file(name).get_slice(name).get_shape()

    def row(self, name, i):
        return self.file(name).get_slice(name)[i : i + 1][0]

    def matrix(self, name):
        """A weight as float32, dequantized if it's FP8."""
        w = self(name)
        if w.dtype == torch.float8_e4m3fn:
            return dequant_fp8(w, self(name + "_scale_inv"))
        return w.float()


def cmd_real(args):
    global DTYPE
    if args.float64:
        DTYPE = torch.float64
        compute_in_float64()
    m = q4()
    from tokenizers import Tokenizer
    from transformers import Qwen4ExpTextConfig

    d = real_dir()
    ck = Checkpoint(d)
    with open(os.path.join(d, "config.json")) as f:
        tc = json.load(f)["text_config"]
    for k in ("mtp", "dtype"):
        tc.pop(k, None)
    layers = args.layers or tc["num_hidden_layers"]
    tc["num_hidden_layers"] = layers
    tc["layer_types"] = tc["layer_types"][:layers]
    tc["ple_layer_ids"] = [i for i in tc.get("ple_layer_ids", []) if i <= layers]
    cfg = Qwen4ExpTextConfig(**tc)
    cfg._attn_implementation = "eager"
    if args.float64:
        cfg._experts_implementation = "eager"  # grouped_mm has no float64

    tok = Tokenizer.from_file(os.path.join(d, "tokenizer-compat", "tokenizer.json"))
    ids = torch.tensor([tok.encode(REAL_PROMPT, add_special_tokens=False).ids])
    print("tokens:", ids.tolist(), file=sys.stderr)

    with torch.device("meta"):
        model = m.Qwen4ExpTextModel(cfg).eval()
    model.embed_tokens = None
    model.rotary_emb = m.Qwen4ExpTextRotaryEmbedding(cfg)
    mixer = model.hyper_connection_mixer
    mixer.to_empty(device="cpu")
    mixer.load_state_dict({k: ck.matrix(PREFIX + "hyper_connection_mixer." + k) for k in mixer.state_dict()})
    mixer.to(DTYPE)

    E, I = cfg.num_experts, cfg.moe_intermediate_size
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            base = f"{PREFIX}layers.{i}.ple.ple_embedding.ngram_embedding"
            scale = ck(base + ".weight_scale").float()
            layer.ple.ple_embedding.ngram_embedding = LazyRows(ck, base, cfg.split_ngram_parts, scale)

    traces = {}

    def load(i):
        def hook(layer, args, kwargs):
            layer.to_empty(device="cpu")
            p = f"{PREFIX}layers.{i}."
            sd = {}
            for k, v in layer.state_dict().items():
                if k == "mlp.experts.gate_up_proj":
                    sd[k] = torch.stack([
                        torch.cat([ck.matrix(f"{p}mlp.experts.{e}.gate_proj.weight"),
                                   ck.matrix(f"{p}mlp.experts.{e}.up_proj.weight")])
                        for e in range(E)])
                elif k == "mlp.experts.down_proj":
                    sd[k] = torch.stack([ck.matrix(f"{p}mlp.experts.{e}.down_proj.weight") for e in range(E)])
                elif v.dtype == torch.long:
                    sd[k] = ck(p + k)
                else:
                    sd[k] = ck.matrix(p + k)
            layer.load_state_dict(sd, strict=True)
            layer.to(DTYPE)
            print(f"layer {i}", file=sys.stderr)
        return hook

    def unload(i):
        def hook(layer, args, output):
            traces[f"layers.{i}"] = output[0].type(torch.float32)  # (not .float(), which --float64 changes)
            layer.to("meta")
        return hook

    for i, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(load(i), with_kwargs=True)
        layer.register_forward_hook(unload(i))

    emb_rows = ck.file(PREFIX + "embed_tokens.weight").get_slice(PREFIX + "embed_tokens.weight")
    emb = torch.stack([emb_rows[int(t) : int(t) + 1][0].float() for t in ids[0]]).to(DTYPE)
    with torch.no_grad():
        hidden = model(inputs_embeds=emb[None], ple_input_ids=ids, use_cache=False).last_hidden_state[0]
        logits = (hidden @ ck("lm_head.weight").float().to(DTYPE).T).type(torch.float32)
        hidden = hidden.type(torch.float32)

    out = {f"trace.{k}": v.contiguous() for k, v in traces.items()}
    out["out"] = hidden.contiguous()
    out["logits"] = logits.contiguous()
    out["input_ids"] = ids[0].to(torch.int32)
    top = logits[-1].topk(5)
    print("top next tokens:", [(tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top.values, top.indices)],
          file=sys.stderr)
    os.makedirs(GOLDEN, exist_ok=True)
    path = os.path.join(GOLDEN, "qwen4_real_f64.safetensors" if args.float64 else "qwen4_real.safetensors")
    save_file(out, path, metadata={"prompt": REAL_PROMPT, "layers": str(layers)})
    print("wrote", path)


TOKENIZER_TEXTS = [
    "",
    " ",
    "a photo of a cat",
    "A Photo Of A CAT, 4k, highly detailed!!!",
    "it's they're we've I'm you'll he'd 'tis IT'S THEY'RE x'\u017f",
    "Price: $1,299.99 (20% off) -- call 555-0123 #deal @shop",
    "  leading and trailing spaces  ",
    "multiple   spaces  inside\t\t and   ",
    "line\nbreaks\r\n\r\n  and \n \n  indents\n   ",
    "\x0b\x0c \x85\x85   x   \u3000\u3000y  \u200b\u200bz \x1c\x1d",
    # Not normalized: decomposed and composed forms stay apart; combining
    # marks stay with their letters.
    "cafe\u0301 vs caf\u00e9 \u1100\u1161\u11a8 \u212b A\u030a",
    "na\u0308ive \u0915\u093f\u0924\u093e\u092c \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35 x\u0336\u0336y",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 \ud55c\uad6d\uc5b4 \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "emoji \U0001f600\U0001f389 and \U0001f468\u200d\U0001f469\u200d\U0001f467 family \U0001f44d\U0001f3fd",
    "\u2160\u2161 \u2460\u2461 \u00bd \u00b2 \ufb01 \uff21\uff22\uff23 \u2122 \u0663\u0664",
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "a <|endoftext|> b <tool_call></tool_call> <|im_start <| im_end|> <|IM_END|>",
    "def f(x):\n    return {'a': [1, 2.5e-3, None]}  # comment\n\n\tif x != y: pass\n",
    "x" * 300,
]


def cmd_tokens(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(real_dir(), "tokenizer-compat", "tokenizer.json"))
    cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in TOKENIZER_TEXTS]
    path = os.path.join(TESTDATA, "tokens.json")
    with open(path, "w") as f:
        json.dump(cases, f, ensure_ascii=False, indent=1)
    print("wrote", path)


def chat_cases():
    weather = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "The city, e.g. Z\u00fcrich"},
                               "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
    search = {"type": "function", "function": {"name": "search", "description": "Search the web.",
                                               "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}
    call = {"type": "function", "function": {"name": "get_weather",
                                             "arguments": {"city": "Z\u00fcrich", "days": 3, "opts": {"units": "C", "x": [1, 2]}}}}
    call2 = {"type": "function", "function": {"name": "search", "arguments": {"q": "line one\nline two"}}}
    user = {"role": "user", "content": "What's the weather in Z\u00fcrich?"}
    return [
        {"messages": [{"role": "user", "content": "Hello!"}], "think": True},
        {"messages": [{"role": "user", "content": "Hello!"}], "think": False},
        {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], "think": True},
        {"messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "\n\n4.  \n", "reasoning_content": "\nSimple arithmetic.\n"},
            {"role": "user", "content": "And 3+3?"},
        ], "think": True},
        {"messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "Bye"},
        ], "think": False},
        {"messages": [user], "tools": [weather, search], "think": True},
        {"messages": [{"role": "system", "content": "Use tools."}, user], "tools": [weather], "think": False},
        {"messages": [
            user,
            {"role": "assistant", "content": "Let me check.", "reasoning_content": "Need the weather tool.", "tool_calls": [call]},
            {"role": "tool", "content": "{\"temp\": 21}"},
            {"role": "assistant", "content": "", "tool_calls": [call2, call]},
            {"role": "tool", "content": "results..."},
            {"role": "tool", "content": "sunny"},
        ], "tools": [weather, search], "think": True},
    ]


def cmd_chat(args):
    sys.path.insert(0, real_dir())
    from encoding_qwen4 import Qwen4ChatEncoder

    enc = Qwen4ChatEncoder(None)
    out = []
    for c in chat_cases():
        kw = {} if c["think"] else {"enable_thinking": False}
        text = enc.render_string(c["messages"], c.get("tools"), add_generation_prompt=True, **kw)
        out.append({**c, "text": text})
    path = os.path.join(TESTDATA, "chat.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tiny")
    r = sub.add_parser("real")
    r.add_argument("--layers", type=int, default=0, help="run only the first N layers")
    r.add_argument("--float64", action="store_true", help="compute in float64")
    sub.add_parser("tokens")
    sub.add_parser("chat")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    {"tiny": cmd_tiny, "real": cmd_real, "tokens": cmd_tokens, "chat": cmd_chat}[args.cmd](args)


if __name__ == "__main__":
    main()
