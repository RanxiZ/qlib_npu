"""Isolated L1 dW computation for the controlled RNA witness."""

import torch


def _tf32_rna(operand):
    # 13 low fraction bits are removed. Increment the magnitude at ties.
    bits = operand.contiguous().view(torch.int32)
    upper = bits >> 13
    rounded = ((upper + ((bits & 0x1FFF) >= 0x1000).to(torch.int32)) << 13)
    return torch.where(torch.isfinite(operand), rounded.view(torch.float32), operand)


def l1_dw(source, gate_gradient, *, convert):
    """Return [192, 64] dW from one fixed, paired [16000, C] operand set.

    The caller supplies identical row ordering for both operands. The result
    uses the local GEMM accumulator. It does not model cuDNN's reduction tree.
    """
    if source.shape != (16000, 64) or gate_gradient.shape != (16000, 192):
        raise ValueError("Expected L1 B800 × T20 flattened operands")
    if source.dtype != torch.float32 or gate_gradient.dtype != torch.float32:
        raise TypeError("The native witness requires FP32 inputs")
    if source.device != gate_gradient.device:
        raise ValueError("The two operands must be on the same device")
    if source.device.type not in ("cpu", "npu"):
        raise ValueError("Use CPU for reference or an isolated 950PR process")
    if source.device.type == "npu":
        policy = torch.npu.matmul
        if policy.allow_hf32 or policy.cube_math_type is not None:
            raise RuntimeError("Disable HF32 and leave cube_math_type unset in the isolated process")
    if convert:
        source = _tf32_rna(source)
        gate_gradient = _tf32_rna(gate_gradient)
    return gate_gradient.transpose(0, 1).matmul(source)
