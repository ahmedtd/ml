"""Generate toolbox/array/testdata/mixed_dtypes.safetensors.

Run with ComfyUI's venv (it has torch and safetensors):

    ~/project/ComfyUI/venv/bin/python -I python/gen_safetensors_testdata.py

The file holds F16, BF16, and F32 tensors written by the reference
safetensors library, plus "expected_*" F32 tensors holding torch's own
conversion of each 16-bit tensor to float32.
"""

import os
import sys

import torch
from safetensors.torch import save_file

special = [
    0.0, -0.0, 1.0, -2.5, 3.140625, 65504.0, -65504.0,
    6.103515625e-05,  # smallest normal f16
    5.960464477539063e-08,  # smallest subnormal f16
    -3.0e-06,  # a subnormal f16
    float("inf"), float("-inf"),
    1e-3, 1234.5, -0.1,
]

gen = torch.Generator().manual_seed(1)
rand = torch.randn(64, generator=gen) * 100

f16 = torch.tensor(special + rand.tolist(), dtype=torch.float32).to(torch.float16)
bf16 = torch.tensor(special + [1e30, -1e-30] + rand.tolist(), dtype=torch.float32).to(torch.bfloat16)
f32_4d = torch.randn(2, 3, 1, 2, generator=gen)

tensors = {
    "f16": f16,
    "bf16": bf16,
    "f32_4d": f32_4d,
    "f16_2d": f16[:30].reshape(5, 6).clone(),
    "expected_f16": f16.to(torch.float32),
    "expected_bf16": bf16.to(torch.float32),
    "expected_f16_2d": f16[:30].reshape(5, 6).to(torch.float32),
}

out = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "..", "toolbox", "array", "testdata", "mixed_dtypes.safetensors")
save_file(tensors, out, metadata={"format": "pt", "note": "test fixture"})
print("wrote", os.path.normpath(out))
