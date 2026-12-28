"""Writes the PyTorch files that torchfile_test.go reads.

Run it in this directory, with PyTorch installed.
"""

from collections import OrderedDict

import torch


def ramp(*shape, dtype=torch.float32):
    n = torch.Size(shape).numel()
    return (torch.arange(n, dtype=torch.float32) / 4 - 1).reshape(shape).to(dtype)


# As Kokoro's voices: just a tensor.
torch.save(ramp(5, 1, 3), "tensor.pt")

# As Kokoro's checkpoint: a dict of modules' state dicts, with metadata.
module = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.LayerNorm(2))
with torch.no_grad():
    for p in module.parameters():
        p.copy_(ramp(*p.shape))
base = ramp(4, 6)
torch.save(
    {
        "net": module.state_dict(),
        "params": OrderedDict(p=torch.nn.Parameter(ramp(2, 2))),
        "views": {
            "base": base,
            "transpose": base.T,
            "slice": base[1:3, ::2],
            "permute": ramp(2, 3, 4).permute(2, 0, 1),
        },
        "dtypes": [
            ramp(3, 3, dtype=d)
            for d in (torch.float16, torch.bfloat16, torch.float64, torch.int64)
        ],
        "scalar": torch.tensor(2.5),
        "empty": torch.zeros(0, 3),
        "epoch": 7,
        "steps": 1 << 40,
        "negative": -(1 << 40),
        "lr": 1e-3,
        "best": None,
        "done": True,
        "name": "test",
        3: (ramp(1), "x"),
    },
    "nested.pt",
)

# What the reader must refuse.
torch.save(ramp(2), "legacy.pt", _use_new_zipfile_serialization=False)
torch.save({"model": torch.nn.Linear(1, 1)}, "module.pt")
torch.save({"x": torch.zeros(1).expand(1000)}, "expanded.pt")
