"""Generate reference outputs for the Go Flux image model (models/flux).

Run with ComfyUI's venv:

    ~/project/ComfyUI/venv/bin/python -I python/gen_flux_golden.py dit

Subcommands:

  dit     One forward pass of the Flux-dev transformer (the DiT), in fp32 on
          the CPU, using ComfyUI's own modules. The whole model at fp32 would
          take 48 GB, so each block's weights are loaded from the checkpoint
          just before it runs and dropped after. The input is a random
          32x32 latent (a 256x256 image), the conditioning of case 0 of
          testdata/golden/flux_conditioning.safetensors (from
          gen_text_encoder_golden.py flux), timestep 0.7 and guidance 3.5.
          Writes testdata/golden/flux_dit.safetensors (gitignored) with the
          inputs, the RoPE tables, the embedder outputs, the activations
          after a few blocks, and the output. For another checkpoint, pass
          --checkpoint and --out; the fp8 test uses
              dit --checkpoint cyberrealisticFlux_v25.safetensors \\
                  --out flux_dit_fp8.safetensors

  vae     The Flux VAE decoder, in fp32 on the CPU, using ComfyUI's Decoder,
          on a random 64x64 latent (a 512x512 image). Writes
          testdata/golden/flux_vae.safetensors with the latent, the
          decoder's input (after the Flux latent format's process_out), the
          activations after conv_in, the mid block and each up level, the
          decoder's output, and the image in [0, 1] (process_output).

  sampling
          ComfyUI's Flux sigma schedules (ModelSamplingFlux and the simple
          scheduler) for several image sizes and step counts, with and
          without the ModelSamplingFlux node, and its Euler sampler
          (k_diffusion sample_euler, with CONST's noise scaling and
          denoising) run with a stand-in model, v = sin(x)*sigma + 0.1x, on
          random noise. Writes testdata/golden/flux_sampling.safetensors.

  sample  Text-to-image sampling with the real DiT (fp32 on the CPU, as in
          dit): 2 Euler steps at 256x256 from seeded noise, with the
          conditioning of case 0, guidance 3.5 and the ModelSamplingFlux
          node's shift. Writes testdata/golden/flux_sample.safetensors with
          the noise, sigmas, each step's velocity, and the final latent.

  lora    As dit, for cyberrealisticFlux_v25.safetensors with three LoRAs,
          which ComfyUI's code loads and merges into the weights in fp32. The
          LoRAs are random, and made here: flux_lora_kohya.safetensors, for
          whole layers and CLIP-L, with alphas; flux_lora_diffusers.safetensors,
          in diffusers' names and shapes; and flux_lora_native.safetensors, in
          Black Forest Labs' names, for a few layers. Writes those, and
          flux_dit_lora.safetensors, which also has two merged CLIP-L weights.

Checkpoints are read from $ML_FLUX_DIR (default ~/project/ComfyUI/models):
diffusion_models/flux1-dev.safetensors and vae/ae.safetensors.
"""

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

COMFY = os.path.expanduser("~/project/ComfyUI")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get("ML_FLUX_DIR", os.path.join(COMFY, "models"))
GOLDEN = os.path.join(REPO, "testdata/golden")

# Flux-dev, as comfy/model_detection.py detects it.
FLUX_DEV = dict(
    in_channels=16,
    out_channels=16,
    vec_in_dim=768,
    context_in_dim=4096,
    hidden_size=3072,
    mlp_ratio=4.0,
    num_heads=24,
    depth=19,
    depth_single_blocks=38,
    axes_dim=[16, 56, 56],
    theta=10000,
    patch_size=2,
    qkv_bias=True,
    guidance_embed=True,
    txt_ids_dims=[],
)


def import_comfy():
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, COMFY)


class BlockLoader:
    """Loads a module's weights from the checkpoint in fp32, and drops them."""

    def __init__(self, path):
        self.f = safe_open(path, "pt")
        self.keys = set(self.f.keys())
        # Some checkpoints prefix every name, as ComfyUI saves them.
        p = "model.diffusion_model."
        self.prefix = p if p + "img_in.weight" in self.keys else ""

        self.patches = {}  # by tensor name, as ModelPatcher has them

    def load(self, module, prefix):
        sd = {}
        for k in module.state_dict():
            ck = self.prefix + prefix + k
            if ck not in self.keys and ck.endswith("_norm.weight"):
                # ComfyUI renames the checkpoint's *_norm.scale on load.
                ck = ck[: -len("weight")] + "scale"
            sd[k] = self.f.get_tensor(ck).to(torch.float32)
            if prefix + k in self.patches:
                import comfy.lora

                sd[k] = comfy.lora.calculate_weight(self.patches[prefix + k], sd[k], prefix + k)
        module.load_state_dict(sd, assign=True, strict=True)

    @staticmethod
    def drop(module):
        module.to_empty(device="meta")


def load_flux(checkpoint):
    """Returns ComfyUI's Flux-dev on the meta device, and its BlockLoader."""
    import comfy.ops
    from comfy.ldm.flux.model import Flux

    loader = BlockLoader(os.path.join(MODELS, "diffusion_models", checkpoint))
    model = Flux(dtype=torch.float32, device="meta", operations=comfy.ops.disable_weight_init, **FLUX_DEV)
    return model, loader


def dit_forward(model, loader, x, context, y, timestep, guidance, save=lambda name, t: None):
    """One forward pass of the DiT on the latent x (1, 16, H, W), as
    Flux._forward and forward_orig do without the patches and options,
    loading each block's weights just before it runs. save is called with
    intermediate activations."""
    from comfy.ldm.flux.layers import timestep_embedding
    from einops import rearrange

    img, img_ids = model.process_img(x)
    txt_ids = torch.zeros((1, context.shape[1], len(FLUX_DEV["axes_dim"])))
    save("img_packed", img)
    for name in ["img_in", "time_in", "guidance_in", "vector_in", "txt_in"]:
        loader.load(getattr(model, name), name + ".")
    img = model.img_in(img)
    vec = model.time_in(timestep_embedding(timestep, 256).to(img.dtype))
    vec = vec + model.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))
    vec = vec + model.vector_in(y)
    txt = model.txt_in(context)
    pe = model.pe_embedder(torch.cat((txt_ids, img_ids), dim=1))
    save("img_in", img)
    save("txt_in", txt)
    save("vec", vec)
    # pe is (1, 1, L, 64, 2, 2) rotation matrices [[cos, -sin], [sin, cos]].
    save("pe_cos", pe[0, 0, :, :, 0, 0])
    save("pe_sin", pe[0, 0, :, :, 1, 0])

    keep_double = {0, 1, len(model.double_blocks) - 1}
    keep_single = {0, 1, len(model.single_blocks) - 1}
    for i, block in enumerate(model.double_blocks):
        loader.load(block, "double_blocks.%d." % i)
        # The blocks update img and txt in place, hence the clones in save.
        img, txt = block(img=img, txt=txt, vec=vec, pe=pe)
        loader.drop(block)
        if i in keep_double:
            save("double.%d.img" % i, img)
            save("double.%d.txt" % i, txt)
    print("  double blocks done", flush=True)

    img = torch.cat((txt, img), 1)
    for i, block in enumerate(model.single_blocks):
        loader.load(block, "single_blocks.%d." % i)
        img = block(img, vec=vec, pe=pe)
        loader.drop(block)
        if i in keep_single:
            save("single.%d" % i, img)
    print("  single blocks done", flush=True)

    img = img[:, txt.shape[1] :, ...]
    loader.load(model.final_layer, "final_layer.")
    img = model.final_layer(img, vec)
    save("final", img)
    h, w = x.shape[2] // 2, x.shape[3] // 2
    return rearrange(img, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h, w=w, ph=2, pw=2)


def write_golden(name, out, meta):
    os.makedirs(GOLDEN, exist_ok=True)
    dst = os.path.join(GOLDEN, name)
    save_file({k: v.contiguous() for k, v in out.items()}, dst, metadata=meta)
    print("wrote", dst)
    for k, v in out.items():
        print("  %-16s %s max |v| %.4g" % (k, tuple(v.shape), v.abs().max().item()))


@torch.no_grad()
def cmd_dit(args):
    import_comfy()
    model, loader = load_flux(args.checkpoint)

    cond = load_file(os.path.join(GOLDEN, "flux_conditioning.safetensors"))
    context, y = cond["txt.0"], cond["vec.0"]
    x = torch.randn((1, 16, 32, 32), generator=torch.Generator().manual_seed(0))
    timestep, guidance = torch.tensor([0.7]), torch.tensor([3.5])

    out = {"x": x, "context": context, "y": y, "timestep": timestep, "guidance": guidance}
    save = lambda name, t: out.__setitem__(name, t.detach().clone())
    save("out", dit_forward(model, loader, x, context, y, timestep, guidance, save))
    write_golden(args.out, out, {"checkpoint": args.checkpoint, "config": json.dumps(FLUX_DEV)})


# The LoRAs of the lora subcommand, and their strengths. Keep in sync with
# dit_test.go.
LORAS = [("flux_lora_kohya.safetensors", 0.8), ("flux_lora_diffusers.safetensors", 1.0), ("flux_lora_native.safetensors", -0.5)]


def make_loras(shapes):
    """Writes random LoRAs for weights of the given shapes, by name."""
    g = torch.Generator().manual_seed(5)

    def pair(out, inp, rank, size=0.005):
        # The product's elements are about size, a tenth or so of the weights'.
        return (torch.randn((out, rank), generator=g) * size / rank**0.5, torch.randn((rank, inp), generator=g))

    layers = {k[: -len(".weight")]: s for k, s in shapes.items() if k.endswith(".weight") and len(s) == 2}
    kohya, diffusers, native = {}, {}, {}

    # Every layer in the blocks, except in some blocks; ranks differ.
    for name, (out, inp) in layers.items():
        if "_blocks." not in name or name.split(".")[1] in ("1", "5"):
            continue
        rank = 2 if "_mlp" in name else 4
        k = "lora_unet_" + name.replace(".", "_")
        up, down = pair(out, inp, rank)
        kohya[k + ".lora_up.weight"], kohya[k + ".lora_down.weight"] = up.half(), down.half()
        kohya[k + ".alpha"] = torch.tensor(rank / 2.0)
    for i in range(12):
        for l, out, inp in [("mlp_fc1", 3072, 768), ("mlp_fc2", 768, 3072), ("self_attn_q_proj", 768, 768), ("self_attn_out_proj", 768, 768)]:
            k = "lora_te1_text_model_encoder_layers_%d_%s" % (i, l)
            kohya[k + ".lora_up.weight"], kohya[k + ".lora_down.weight"] = pair(out, inp, 4)
            kohya[k + ".alpha"] = torch.tensor(1.0)

    H = FLUX_DEV["hidden_size"]
    def add(name, out, inp):
        up, down = pair(out, inp, 3)
        diffusers["transformer." + name + ".lora_B.weight"] = up.bfloat16()
        diffusers["transformer." + name + ".lora_A.weight"] = down.bfloat16()
    for i in range(FLUX_DEV["depth"]):
        p = "transformer_blocks.%d." % i
        for n in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_out.0", "attn.to_add_out"]:
            add(p + n, H, H)
        for n in ["ff", "ff_context"]:
            add(p + n + ".net.0.proj", 4 * H, H)
            add(p + n + ".net.2", H, 4 * H)
        add(p + "norm1.linear", 6 * H, H)
        add(p + "norm1_context.linear", 6 * H, H)
    for i in range(FLUX_DEV["depth_single_blocks"]):
        p = "single_transformer_blocks.%d." % i
        for n in ["attn.to_q", "attn.to_k", "attn.to_v"]:
            add(p + n, H, H)
        add(p + "proj_mlp", 4 * H, H)
        add(p + "proj_out", H, 5 * H)
        add(p + "norm.linear", 3 * H, H)
    add("x_embedder", H, 64)
    add("context_embedder", H, 4096)
    add("proj_out", 64, H)
    add("norm_out.linear", 2 * H, H)
    for n, inp in [("timestep", 256), ("guidance", 256), ("text", 768)]:
        add("time_text_embed.%s_embedder.linear_1" % n, H, inp)
        add("time_text_embed.%s_embedder.linear_2" % n, H, H)

    for name in ["double_blocks.3.img_attn.qkv", "double_blocks.1.txt_mlp.0", "single_blocks.37.linear2", "final_layer.linear"]:
        up, down = pair(*layers[name], 5)
        native["diffusion_model." + name + ".lora_B.weight"], native["diffusion_model." + name + ".lora_A.weight"] = up, down
    up, down = pair(3 * H, H, 2)
    native["diffusion_model.single_blocks.7.linear1_qkv.lora_up.weight"], native["diffusion_model.single_blocks.7.linear1_qkv.lora_down.weight"] = up, down

    for (name, _), sd in zip(LORAS, (kohya, diffusers, native)):
        save_file(sd, os.path.join(GOLDEN, name))


@torch.no_grad()
def cmd_lora(args):
    import_comfy()
    import types

    import comfy.lora
    import comfy.model_base

    model, loader = load_flux(args.checkpoint)
    shapes = {k: v.shape for k, v in model.state_dict().items()}
    make_loras(shapes)

    # Just enough of ComfyUI's model objects to map the LoRAs' names.
    class FakeFlux(comfy.model_base.Flux):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.model_config = types.SimpleNamespace(unet_config=FLUX_DEV)

        def state_dict(self):
            return {"diffusion_model." + k: v for k, v in model.state_dict().items()}

    clip = load_file(os.path.join(MODELS, "text_encoders", "clip_l.safetensors"))
    clip = {"clip_l.transformer." + k: v.float() for k, v in clip.items()}
    key_map = comfy.lora.model_lora_keys_unet(FakeFlux(), {})
    key_map = comfy.lora.model_lora_keys_clip(types.SimpleNamespace(state_dict=lambda: clip), key_map)
    patches = {}
    for name, strength in LORAS:
        sd = load_file(os.path.join(GOLDEN, name))
        loaded = comfy.lora.load_lora(sd, key_map)
        # As ModelPatcher.add_patches does.
        for k, v in loaded.items():
            key, offset, fn = (k, None, None) if isinstance(k, str) else (tuple(k) + (None,))[:3]
            patches.setdefault(key, []).append((strength, v, 1.0, offset, fn))
        print("  %s: %d tensors, %d patches" % (name, len(sd), len(loaded)))
    p = "diffusion_model."
    loader.patches = {k[len(p) :]: v for k, v in patches.items() if k.startswith(p)}

    inp = load_file(os.path.join(GOLDEN, "flux_dit_fp8.safetensors"))
    out = {k: inp[k] for k in ["x", "context", "y", "timestep", "guidance"]}
    save = lambda name, t: out.__setitem__(name, t.detach().clone())
    save("out", dit_forward(model, loader, inp["x"], inp["context"], inp["y"], inp["timestep"], inp["guidance"], save))
    print("  the LoRAs change the output by up to %.3g, of %.3g" % ((out["out"] - inp["out"]).abs().max(), inp["out"].abs().max()))
    for k in ["text_model.encoder.layers.0.mlp.fc1", "text_model.encoder.layers.11.self_attn.q_proj"]:
        key = "clip_l.transformer." + k + ".weight"
        out["clip." + k] = comfy.lora.calculate_weight(patches[key], clip[key].clone(), key)
    write_golden("flux_dit_lora.safetensors", out, {"checkpoint": args.checkpoint, "loras": json.dumps(LORAS)})


@torch.no_grad()
def cmd_sample(args):
    import_comfy()
    import comfy.latent_formats
    import comfy.model_sampling as ms
    from comfy.k_diffusion.sampling import sample_euler
    from comfy.samplers import simple_scheduler

    class Sampling(ms.ModelSamplingFlux, ms.CONST):
        pass

    model, loader = load_flux(args.checkpoint)
    cond = load_file(os.path.join(GOLDEN, "flux_conditioning.safetensors"))
    context, y = cond["txt.0"], cond["vec.0"]
    guidance = torch.tensor([3.5])

    # 256x256 with the ModelSamplingFlux node's shift (0.5 at 256 tokens).
    m = Sampling()
    m.set_parameters(shift=0.5)
    sigmas = simple_scheduler(m, args.steps)
    noise = torch.randn((1, 16, 32, 32), generator=torch.Generator().manual_seed(3))
    empty = comfy.latent_formats.Flux().process_in(torch.zeros_like(noise))
    x = m.noise_scaling(sigmas[0], noise, empty)

    out = {"noise": noise, "sigmas": sigmas, "context": context, "y": y, "guidance": guidance}

    def denoise(x, sigma):
        v = dit_forward(model, loader, x, context, y, sigma, guidance)
        out["v.%d" % len([k for k in out if k.startswith("v.")])] = v.clone()
        return m.calculate_denoised(sigma, v, x)

    out["out"] = sample_euler(denoise, x, sigmas, disable=True)
    write_golden("flux_sample.safetensors", out, {"checkpoint": args.checkpoint, "steps": str(args.steps)})


# The Flux VAE, as comfy/sd.py configures it for ae.safetensors.
FLUX_VAE = dict(
    double_z=True,
    z_channels=16,
    resolution=256,
    in_channels=3,
    out_ch=3,
    ch=128,
    ch_mult=[1, 2, 4, 4],
    num_res_blocks=2,
    attn_resolutions=[],
    dropout=0.0,
)


@torch.no_grad()
def cmd_vae(args):
    import_comfy()
    import comfy.latent_formats
    from comfy.ldm.modules.diffusionmodules.model import Decoder

    sd = load_file(os.path.join(MODELS, "vae", args.checkpoint))
    dec = Decoder(**FLUX_VAE)
    dec.load_state_dict({k[len("decoder.") :]: v.float() for k, v in sd.items() if k.startswith("decoder.")}, strict=True)
    dec.eval()

    latent = torch.randn((1, 16, 64, 64), generator=torch.Generator().manual_seed(1))
    z = comfy.latent_formats.Flux().process_out(latent.clone())
    out = {"latent": latent, "z": z}
    save = lambda name, t: out.__setitem__(name, t.detach().clone().contiguous())

    # Decoder.forward, unrolled to save activations.
    h = dec.conv_in(z)
    save("conv_in", h)
    h = dec.mid.block_1(h)
    save("mid.block_1", h)
    h = dec.mid.attn_1(h)
    save("mid.attn_1", h)
    h = dec.mid.block_2(h)
    save("mid", h)
    for i in reversed(range(dec.num_resolutions)):
        for j in range(dec.num_res_blocks + 1):
            h = dec.up[i].block[j](h)
        if i != 0:
            h = dec.up[i].upsample(h)
        save("up.%d" % i, h)
    h = dec.conv_out(torch.nn.functional.silu(dec.norm_out(h)))
    save("decoded", h)
    save("image", torch.clamp((h + 1.0) / 2.0, 0.0, 1.0))

    os.makedirs(GOLDEN, exist_ok=True)
    dst = os.path.join(GOLDEN, "flux_vae.safetensors")
    save_file(out, dst, metadata={"checkpoint": args.checkpoint, "config": json.dumps(FLUX_VAE)})
    print("wrote", dst)
    for k, v in out.items():
        print("  %-16s %s max |v| %.4g" % (k, tuple(v.shape), v.abs().max().item()))


# (width, height, steps, whether the ModelSamplingFlux node is used).
SCHEDULES = [
    (1024, 1024, 20, True),
    (1024, 1024, 20, False),
    (512, 512, 4, True),
    (768, 1344, 28, True),
    (256, 256, 1, True),
    (1360, 768, 50, True),
]


@torch.no_grad()
def cmd_sampling(args):
    import_comfy()
    import comfy.latent_formats
    import comfy.model_sampling as ms
    from comfy.k_diffusion.sampling import sample_euler
    from comfy.samplers import simple_scheduler

    class Sampling(ms.ModelSamplingFlux, ms.CONST):
        pass

    def model_sampling(width, height, node):
        m = Sampling()
        if node:
            # comfy_extras/nodes_model_advanced.py ModelSamplingFlux.patch,
            # with its defaults.
            max_shift, base_shift = 1.15, 0.5
            mm = (max_shift - base_shift) / (4096 - 256)
            b = base_shift - mm * 256
            m.set_parameters(shift=(width * height / (8 * 8 * 2 * 2)) * mm + b)
        return m

    out = {}
    for i, (w, h, steps, node) in enumerate(SCHEDULES):
        m = model_sampling(w, h, node)
        out["sigmas.%d" % i] = simple_scheduler(m, steps)
        out["shift.%d" % i] = torch.tensor([m.shift], dtype=torch.float32)

    # Euler with a stand-in model, as KSampler runs it for txt2img.
    m = model_sampling(1024, 1024, True)
    sigmas = simple_scheduler(m, 6)
    noise = torch.randn((1, 16, 8, 8), generator=torch.Generator().manual_seed(2))
    empty = comfy.latent_formats.Flux().process_in(torch.zeros_like(noise))
    x = m.noise_scaling(sigmas[0], noise, empty)
    steps = []

    def model(x, sigma):
        v = torch.sin(x) * sigma.reshape(-1, 1, 1, 1) + 0.1 * x
        return m.calculate_denoised(sigma, v, x)

    x = sample_euler(model, x, sigmas, callback=lambda d: steps.append(d["x"].clone()), disable=True)
    out["euler.sigmas"] = sigmas
    out["euler.noise"] = noise
    for i, s in enumerate(steps):
        out["euler.x.%d" % i] = s
    out["euler.out"] = x

    os.makedirs(GOLDEN, exist_ok=True)
    dst = os.path.join(GOLDEN, "flux_sampling.safetensors")
    save_file({k: v.contiguous() for k, v in out.items()}, dst, metadata={"schedules": json.dumps(SCHEDULES)})
    print("wrote", dst)
    for i in range(len(SCHEDULES)):
        print(" ", SCHEDULES[i], "shift %.6f" % out["shift.%d" % i].item(), out["sigmas.%d" % i][:4].tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dit")
    d.add_argument("--checkpoint", default="flux1-dev.safetensors")
    d.add_argument("--out", default="flux_dit.safetensors")
    d.set_defaults(fn=cmd_dit)
    lo = sub.add_parser("lora")
    lo.add_argument("--checkpoint", default="cyberrealisticFlux_v25.safetensors")
    lo.set_defaults(fn=cmd_lora)
    v = sub.add_parser("vae")
    v.add_argument("--checkpoint", default="ae.safetensors")
    v.set_defaults(fn=cmd_vae)
    sub.add_parser("sampling").set_defaults(fn=cmd_sampling)
    sp = sub.add_parser("sample")
    sp.add_argument("--checkpoint", default="flux1-dev.safetensors")
    sp.add_argument("--steps", type=int, default=2)
    sp.set_defaults(fn=cmd_sample)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
