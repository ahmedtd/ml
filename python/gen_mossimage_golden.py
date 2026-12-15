"""Generate reference outputs for the Go MOSS-Image model, from its release.

MOSS-Image's reference is the release's own pipeline_moss_image.py (diffusers)
and Qwen3.5 in transformers. ComfyUI's venv has torch and transformers, but not
diffusers, so run this with a venv that adds it:

    ~/project/ComfyUI/venv/bin/python -m venv /tmp/mossref
    echo ~/project/ComfyUI/venv/lib/python3.14/site-packages \\
        > /tmp/mossref/lib/python3.14/site-packages/comfyui.pth
    /tmp/mossref/bin/pip install 'huggingface-hub<2' 'diffusers>=0.38,<0.40'
    /tmp/mossref/bin/python -I python/gen_mossimage_golden.py tiny

Subcommands:

  tokens  Qwen3.5's token ids of some texts, and of prompts as MOSS-Image
          formats them. Committed: models/mossimage/testdata/prompt_tokens.json.

  tiny    Small models with random weights and what the reference computes
          with them in fp32. Committed, so that the models are tested without
          their checkpoints:
            models/mossimage/testdata/tiny.safetensors: the DiT, its sigma
              schedules, and sampling with CFG and a skipped block;
            models/mossimage/testdata/tiny_vae.safetensors: the FLUX.2 VAE's
              decoder;
            models/qwen35/testdata/tiny.safetensors: the Qwen3.5 text model.

  text    The text encoder's output for TEXT_PROMPTS (and each layer's for the
          first), in fp32 on the CPU, loading each layer just before it runs.
          Writes testdata/golden/mossimage_text.safetensors.

  dit     One forward pass of the DiT in fp32 on the CPU, on a random 16x16
          latent (a 256x256 image) and the first prompt's encoding from text
          (run that first), at timestep 700, with and without block 22.
          Writes testdata/golden/mossimage_dit.safetensors.

  vae     The VAE's decoding of a random 16x16 latent, in fp32 on the CPU.
          Writes testdata/golden/mossimage_vae.safetensors.

The release is OpenMOSS-Team/MOSS-Image-Base in the Hugging Face cache, or
$ML_MOSS_DIR.
"""

import argparse
import importlib.util
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GOLDEN = os.path.join(ROOT, "testdata", "golden")
MOSS_TESTDATA = os.path.join(ROOT, "models", "mossimage", "testdata")
QWEN35_TESTDATA = os.path.join(ROOT, "models", "qwen35", "testdata")

TEXT_PROMPTS = [
    "A cat holding a sign that says hello world",
    "",
    "一只橘猫坐在窗台上，阳光洒在它的毛上。",
    "best quality, highres, 1girl, blue hair, @foo bar\nA poster with the title \"EXPLORE\" at the top.",
]

TOKEN_TEXTS = [
    "hello world",
    "A cat holding a sign that says hello world",
    "  leading spaces, trailing  ",
    "Numbers 1234567 and 3.14159",
    "line one\nline two\n\n\nthree",
    "tabs\tand\r\nwindows",
    "一只橘猫坐在窗台上，阳光洒在它的毛上。",
    "Ｆｕｌｌｗｉｄｔｈ and café and naïve and é",
    "emoji 🐱🎨 and symbols ©®™ ∑∫",
    "don't won't I'M you'll",
    "<|im_start|>user\nhi<|im_end|>",
    "<think>\n",
    "a <|endoftext|> b",
    "हिन्दी और ภาษาไทย and العربية",
]


def release_dir():
    d = os.environ.get("ML_MOSS_DIR")
    if d:
        return d
    from huggingface_hub import snapshot_download

    return snapshot_download("OpenMOSS-Team/MOSS-Image-Base", local_files_only=True)


def pipeline_module(d):
    spec = importlib.util.spec_from_file_location("pipeline_moss_image", os.path.join(d, "pipeline_moss_image.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def format_prompt(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )


def cmd_tokens(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(release_dir(), "tokenizer"))
    cases = {
        "texts": [{"Text": t, "IDs": tok(t)["input_ids"]} for t in TOKEN_TEXTS],
        "prompts": [
            {"Text": p, "Formatted": format_prompt(tok, p), "IDs": tok(format_prompt(tok, p))["input_ids"]}
            for p in TEXT_PROMPTS
        ],
    }
    os.makedirs(MOSS_TESTDATA, exist_ok=True)
    path = os.path.join(MOSS_TESTDATA, "prompt_tokens.json")
    with open(path, "w") as f:
        json.dump(cases, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path)


def randomize_norms(model, gen):
    # Norm weights start as ones or zeros; random ones test that they're used.
    for name, p in model.named_parameters():
        if "norm" in name:
            p.data = p.data + 0.3 * torch.randn(p.shape, generator=gen)


def round_matrices(model):
    """Rounds the model's matrices to bf16, as the Go models store them; it
    computes with them in fp32."""
    for p in model.parameters():
        if p.dim() == 2:
            p.data = p.data.bfloat16().float()


def bf16_matrices(state):
    return {k: (v.bfloat16() if v.dim() == 2 else v).contiguous() for k, v in state.items()}


def cmd_tiny(args):
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    m = pipeline_module(release_dir())

    # The DiT. Head size 16, so two RoPE bands per axis.
    dit = m.MOSSImageTransformer(
        dim=32, ffn_dim=48, num_heads=2, num_layers=4, text_dim=20, freq_dim=16, latent_channels=8
    ).eval()
    randomize_norms(dit, gen)
    round_matrices(dit)
    out = bf16_matrices({f"weights.{k}": v for k, v in dit.state_dict().items() if k != "rope.bands"})
    x = torch.randn(1, 8, 4, 6, generator=gen)
    txt = torch.randn(1, 5, 20, generator=gen)
    neg = torch.randn(1, 3, 20, generator=gen)
    traces = {}
    hooks = [dit.text_embedder.register_forward_hook(lambda mod, i, o: traces.__setitem__("text", o[0]))]
    for i, layer in enumerate(dit.layers):
        hooks.append(layer.register_forward_hook(lambda mod, inp, o, i=i: traces.__setitem__(f"layers.{i}", o[0])))
    with torch.no_grad():
        out["out"] = dit(x, 700.0, txt).sample[0]
        for h in hooks:
            h.remove()
        out["out_skip"] = dit(x, 700.0, txt, skip_layers=[1, 2]).sample[0]
    out.update({f"trace.{k}": v for k, v in traces.items()})
    out.update({"x": x[0], "txt": txt[0], "neg": neg[0]})

    sched = m.MOSSImageScheduler()
    for steps in [1, 2, 8, 25, 50, 100, 200]:
        sched.set_timesteps(steps)
        out[f"sigmas.{steps}"] = sched.sigmas.float()
        out[f"timesteps.{steps}"] = sched.timesteps.float()
    pipe = m.MOSSImagePipeline(dit, m.MOSSImageScheduler())
    pipe.set_progress_bar_config(disable=True)
    sampled = pipe(
        prompt_embeds=txt, negative_prompt_embeds=neg, latents=x, height=64, width=96,
        num_inference_steps=6, guidance_scale=3.0, uncond_skip_layers=(2,), output_type="latent",
    ).images
    out["sampled"] = sampled[0]
    path = os.path.join(MOSS_TESTDATA, "tiny.safetensors")
    save_file({k: v.contiguous() for k, v in out.items()}, path)
    print("wrote", path)

    # The VAE's decoder.
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2(
        down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
        block_out_channels=(8, 16), decoder_block_out_channels=(8, 16), layers_per_block=1,
        latent_channels=4, norm_num_groups=4,
    ).eval()
    randomize_norms(vae, gen)
    vae.bn.running_mean = torch.randn(16, generator=gen)
    vae.bn.running_var = torch.rand(16, generator=gen) + 0.5
    latent = torch.randn(1, 16, 3, 5, generator=gen)
    out = {k: v.contiguous() for k, v in vae.state_dict().items() if k.split(".")[0] in ("decoder", "post_quant_conv", "bn")}
    out["latent"] = latent[0]
    out["decoded"] = vae_decode(vae, latent)
    path = os.path.join(MOSS_TESTDATA, "tiny_vae.safetensors")
    save_file(out, path)
    print("wrote", path)

    # Qwen3.5's text model: three linear attention layers and a full one.
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )
    cfg._attn_implementation = "eager"
    lm = Qwen3_5TextModel(cfg).eval()
    randomize_norms(lm, gen)
    for layer in lm.layers:
        if hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            la.A_log.data = torch.randn(la.A_log.shape, generator=gen)
            la.dt_bias.data = torch.randn(la.dt_bias.shape, generator=gen)
    round_matrices(lm)
    ids = torch.randint(0, 64, (1, 13), generator=gen)
    traces = {}
    for i, layer in enumerate(lm.layers):
        layer.register_forward_hook(lambda mod, inp, o, i=i: traces.__setitem__(f"layers.{i}", o[0]))
    with torch.no_grad():
        hidden = lm(input_ids=ids, use_cache=False).last_hidden_state[0]
    out = bf16_matrices({f"language_model.{k}": v for k, v in lm.state_dict().items()})
    out.update({f"trace.{k}": v.contiguous() for k, v in traces.items()})
    out["out"] = hidden
    out["input_ids"] = ids.to(torch.int32)
    os.makedirs(QWEN35_TESTDATA, exist_ok=True)
    path = os.path.join(QWEN35_TESTDATA, "tiny.safetensors")
    save_file(out, path)
    print("wrote", path)


def vae_decode(vae, latents):
    """The pipeline's decoding, to (H, W, 3) in [-1, 1], unclamped."""
    bn = vae.bn
    eps = vae.config.batch_norm_eps
    z = latents * (bn.running_var + eps).sqrt().view(1, -1, 1, 1) + bn.running_mean.view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    with torch.no_grad():
        return vae.decode(z, return_dict=False)[0][0].permute(1, 2, 0).contiguous()


def cmd_text(args):
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    d = release_dir()
    tok = AutoTokenizer.from_pretrained(os.path.join(d, "tokenizer"))
    with open(os.path.join(d, "text_encoder", "config.json")) as f:
        cfg = Qwen3_5TextConfig(**json.load(f)["text_config"])
    cfg._attn_implementation = "eager"
    with open(os.path.join(d, "text_encoder", "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    files = {}

    def tensor(name):
        fname = where[name]
        if fname not in files:
            files[fname] = safe_open(os.path.join(d, "text_encoder", fname), "pt")
        return files[fname].get_tensor(name).float()

    def embeddings():
        name = "language_model.embed_tokens.weight"
        if where[name] not in files:
            files[where[name]] = safe_open(os.path.join(d, "text_encoder", where[name]), "pt")
        return files[where[name]].get_slice(name)

    with torch.device("meta"):
        model = q.Qwen3_5TextModel(cfg).eval()
    model.embed_tokens = None
    model.rotary_emb = q.Qwen3_5TextRotaryEmbedding(cfg)
    model.norm.to_empty(device="cpu")
    model.norm.load_state_dict({"weight": tensor("language_model.norm.weight")})

    traces = {}

    def load(i):
        def hook(layer, args):
            layer.to_empty(device="cpu")
            prefix = f"language_model.layers.{i}."
            layer.load_state_dict({k: tensor(prefix + k) for k in layer.state_dict()}, strict=True)
        return hook

    def unload(i):
        def hook(layer, args, output):
            traces[i] = (output[0] if isinstance(output, tuple) else output)[0].clone()
            layer.to("meta")
        return hook

    for i, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(load(i))
        layer.register_forward_hook(unload(i))

    out = {}
    for p, prompt in enumerate(TEXT_PROMPTS):
        ids = tok(format_prompt(tok, prompt), return_tensors="pt")["input_ids"]
        rows = embeddings()
        emb = torch.stack([rows[int(t) : int(t) + 1][0].float() for t in ids[0]])
        with torch.no_grad():
            hidden = model(inputs_embeds=emb[None], use_cache=False).last_hidden_state[0]
        out[f"input_ids.{p}"] = ids[0].to(torch.int32)
        out[f"out.{p}"] = hidden
        if p == 0:
            for i, v in traces.items():
                out[f"trace.layers.{i}"] = v
        print(f"prompt {p}: {ids.shape[1]} tokens", file=sys.stderr)
    out = {k: v.contiguous() for k, v in out.items()}
    os.makedirs(GOLDEN, exist_ok=True)
    path = os.path.join(GOLDEN, "mossimage_text.safetensors")
    save_file(out, path, metadata={"prompts": json.dumps(TEXT_PROMPTS, ensure_ascii=False)})
    print("wrote", path)


def cmd_dit(args):
    d = release_dir()
    m = pipeline_module(d)
    text_path = os.path.join(GOLDEN, "mossimage_text.safetensors")
    with safe_open(text_path, "pt") as f:
        txt = f.get_tensor("out.0")
    dit = m.MOSSImageTransformer.from_pretrained(os.path.join(d, "transformer"), torch_dtype=torch.float32).eval()
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, 128, 16, 16, generator=gen)
    traces = {}
    hooks = [dit.text_embedder.register_forward_hook(lambda mod, i, o: traces.__setitem__("text", o[0]))]
    for i, layer in enumerate(dit.layers):
        hooks.append(layer.register_forward_hook(lambda mod, inp, o, i=i: traces.__setitem__(f"layers.{i}", o[0])))
    out = {"x": x[0], "txt": txt}
    with torch.no_grad():
        out["out"] = dit(x, 700.0, txt[None]).sample[0]
        for h in hooks:
            h.remove()
        out["out_skip22"] = dit(x, 700.0, txt[None], skip_layers=[22]).sample[0]
    out.update({f"trace.{k}": v for k, v in traces.items()})
    path = os.path.join(GOLDEN, "mossimage_dit.safetensors")
    save_file({k: v.contiguous() for k, v in out.items()}, path)
    print("wrote", path)


def cmd_vae(args):
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2.from_pretrained(os.path.join(release_dir(), "vae"), torch_dtype=torch.float32).eval()
    gen = torch.Generator().manual_seed(0)
    latent = torch.randn(1, 128, 16, 16, generator=gen)
    out = {"latent": latent[0], "decoded": vae_decode(vae, latent)}
    path = os.path.join(GOLDEN, "mossimage_vae.safetensors")
    save_file(out, path)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["tokens", "tiny", "text", "dit", "vae"])
    args = p.parse_args()
    os.makedirs(GOLDEN, exist_ok=True)
    globals()["cmd_" + args.cmd](args)


if __name__ == "__main__":
    main()
