"""Opt-in L1 training input projection, with the existing FP32 Linear VJP."""
import torch
from torch.nn import functional as F


def rna10(value):
    """TF32-width ties-away for finite FP32, preserving signed zero and nonfinites."""
    if value.dtype != torch.float32:
        raise TypeError("The native projection witness is for FP32 operands")
    bits = value.contiguous().view(torch.int32)
    upper = bits >> 13
    tail = bits & 8191
    rounded = ((upper + (tail >= 4096).to(torch.int32)) * 8192).view(torch.float32)
    return torch.where(torch.isfinite(value), rounded, value)


class L1InputRNA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        if x.device.type == "npu" and (torch.npu.matmul.allow_hf32 or torch.npu.matmul.cube_math_type is not None):
            raise RuntimeError("Explicit RNA operands must use the ordinary FP32 matmul path")
        ctx.save_for_backward(x, weight)
        return F.linear(rna10(x), rna10(weight))

    @staticmethod
    def backward(ctx, output_grad):
        x, weight = ctx.saved_tensors
        if x.device.type == "npu" and (torch.npu.matmul.allow_hf32 or torch.npu.matmul.cube_math_type is not None):
            raise RuntimeError("RNA forward must not change the existing FP32 backward policy")
        grad = output_grad.reshape(-1, weight.shape[0])
        inputs = x.reshape(-1, weight.shape[1])
        dx = grad.matmul(weight).reshape_as(x) if ctx.needs_input_grad[0] else None
        dw = grad.transpose(0, 1).matmul(inputs) if ctx.needs_input_grad[1] else None
        return dx, dw


def l1_training_projection(x, weight):
    if x.ndim != 3 or x.shape[1:] != (20, 64) or weight.shape != (192, 64):
        raise ValueError("Unexpected ALSTM L1 training projection shape")
    return L1InputRNA.apply(x, weight)
