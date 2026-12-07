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
          after a few blocks, and the output.

  vae     The Flux VAE decoder, in fp32 on the CPU, using ComfyUI's Decoder,
          on a random 64x64 latent (a 512x512 image). Writes
          testdata/golden/flux_vae.safetensors with the latent, the
          decoder's input (after the Flux latent format's process_out), the
          activations after conv_in, the mid block and each up level, the
          decoder's output, and the image in [0, 1] (process_output).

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

    def load(self, module, prefix):
        sd = {}
        for k in module.state_dict():
            ck = prefix + k
            if ck not in self.keys and ck.endswith("_norm.weight"):
                # ComfyUI renames the checkpoint's *_norm.scale on load.
                ck = ck[: -len("weight")] + "scale"
            sd[k] = self.f.get_tensor(ck).to(torch.float32)
        module.load_state_dict(sd, assign=True, strict=True)

    @staticmethod
    def drop(module):
        module.to_empty(device="meta")


@torch.no_grad()
def cmd_dit(args):
    import_comfy()
    import comfy.ops
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.flux.model import Flux
    from einops import rearrange

    path = os.path.join(MODELS, "diffusion_models", args.checkpoint)
    loader = BlockLoader(path)
    model = Flux(dtype=torch.float32, device="meta", operations=comfy.ops.disable_weight_init, **FLUX_DEV)

    cond = load_file(os.path.join(GOLDEN, "flux_conditioning.safetensors"))
    context, y = cond["txt.0"], cond["vec.0"]
    x = torch.randn((1, 16, 32, 32), generator=torch.Generator().manual_seed(0))
    timestep, guidance = torch.tensor([0.7]), torch.tensor([3.5])

    out = {"x": x, "context": context, "y": y, "timestep": timestep, "guidance": guidance}
    save = lambda name, t: out.__setitem__(name, t.detach().clone().contiguous())

    # As Flux._forward and forward_orig do, without the patches and options.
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
        print("double block", i, flush=True)

    img = torch.cat((txt, img), 1)
    for i, block in enumerate(model.single_blocks):
        loader.load(block, "single_blocks.%d." % i)
        img = block(img, vec=vec, pe=pe)
        loader.drop(block)
        if i in keep_single:
            save("single.%d" % i, img)
        print("single block", i, flush=True)

    img = img[:, txt.shape[1] :, ...]
    loader.load(model.final_layer, "final_layer.")
    img = model.final_layer(img, vec)
    save("final", img)
    h, w = x.shape[2] // 2, x.shape[3] // 2
    save("out", rearrange(img, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h, w=w, ph=2, pw=2))

    os.makedirs(GOLDEN, exist_ok=True)
    dst = os.path.join(GOLDEN, "flux_dit.safetensors")
    meta = {"checkpoint": args.checkpoint, "config": json.dumps(FLUX_DEV)}
    save_file(out, dst, metadata=meta)
    print("wrote", dst)
    for k, v in out.items():
        print("  %-16s %s max |v| %.4g" % (k, tuple(v.shape), v.abs().max().item()))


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dit")
    d.add_argument("--checkpoint", default="flux1-dev.safetensors")
    d.set_defaults(fn=cmd_dit)
    v = sub.add_parser("vae")
    v.add_argument("--checkpoint", default="ae.safetensors")
    v.set_defaults(fn=cmd_vae)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
