"""Finite FP32 RNE10 forward, original-operand proxy linear VJP."""
import torch
import torch.nn.functional as F

def rounded(value):
    assert value.dtype == torch.float32
    bits = value.contiguous().view(torch.int32)
    upper = bits >> 13
    tail = bits & 8191
    inc = (tail > 4096) | ((tail == 4096) & ((upper & 1) != 0))
    return ((upper + inc.int()) * 8192).view(torch.float32)


class InputRNE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias):
        assert not torch.npu.matmul.allow_hf32
        assert x.dtype == w.dtype == torch.float32
        ctx.save_for_backward(x, w)
        return F.linear(rounded(x), rounded(w), bias)

    @staticmethod
    def backward(ctx, gradient):
        assert not torch.npu.matmul.allow_hf32
        x, w = ctx.saved_tensors
        g = gradient.reshape(-1, gradient.shape[-1])
        xx = x.reshape(-1, x.shape[-1])
        return (g.matmul(w).reshape_as(x) if ctx.needs_input_grad[0] else None,
                g.T.matmul(xx) if ctx.needs_input_grad[1] else None,
                g.sum(0) if ctx.needs_input_grad[2] else None)
