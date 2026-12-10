"""Register the mature projection boundary in the CANNBot TTK runtime."""
import runpy

import torch
import torch_npu
from torch.nn import functional as F

LIB = torch.library.Library("gru_l1_fp32_validation", "DEF")
LIB.define("projection_words(Tensor seed, int sign) -> Tensor")


def projection_words(seed, sign):
    assert seed.shape == (800, 64) and seed.dtype == torch.float32
    x = torch.zeros_like(seed)
    w = seed.new_zeros((192, 64))
    mids = seed.new_tensor([1, 1+2**-11-2**-23, 1+2**-11, 1+2**-11+2**-23, 1+2**-10])
    x[:5, 20] = sign*mids
    x[:, 21] = sign
    x[:, 22:24] = 1
    w[128, 20:22] = seed.new_tensor([2, -2])
    w[129:134, 22] = 2*sign*mids
    w[129:134, 23] = -2*sign
    prior = torch.npu.matmul.allow_hf32
    try:
        torch.npu.matmul.allow_hf32 = False
        # Canonicalize signed zeros to keep the witness focused on mantissa conversion.
        return (F.linear(x, w)[:5, 128:134] + 0.0).contiguous().view(torch.int32)
    finally:
        torch.npu.matmul.allow_hf32 = prior


LIB.impl("projection_words", projection_words, "PrivateUse1")

if __name__ == "__main__":
    runpy.run_module("ttk", run_name="__main__")
