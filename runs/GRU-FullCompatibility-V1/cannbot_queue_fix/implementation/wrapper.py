"""Isolated dW candidate; importing this module does not load or execute NPU code."""
from pathlib import Path
import torch

def load_library(path=None):
    path = Path(path or Path(__file__).parent / 'build/libop_l1_dw_rna_reg.so').resolve()
    torch.ops.load_library(str(path))
    return path

def pack(source, gate):
    return torch.ops.op_l1_dw_rna_reg.pack(source, gate)

def l1_dw(source, gate_gradient):
    if source.device.type != 'npu':
        raise ValueError('NPU candidate requires NPU inputs')
    policy = torch.npu.matmul
    if policy.allow_hf32 or policy.cube_math_type is not None:
        raise RuntimeError('ordinary FP32 required: allow_hf32=False, cube_math_type=None')
    source, gate_gradient = pack(source, gate_gradient)
    return gate_gradient.transpose(0, 1).matmul(source)
