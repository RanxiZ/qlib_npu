"""Compare compiled NPU primitive outputs with the CPU port on the same host."""
import ctypes
import json
from pathlib import Path

import torch

from activation_tables import activation_tables


def check_primitives():
    directory = Path(__file__).resolve().parent
    device = torch.device("npu:0")
    cpu = ctypes.CDLL(str(directory / "libreference.so")).reference_primitives
    dev = ctypes.CDLL(str(directory / "libaligned_gru.so")).launch_check_activation
    cpu.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2
    dev.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    cpu.restype = dev.restype = None
    tables = activation_tables(device)
    stream = torch.npu.current_stream(device).npu_stream
    for op, (name, exp, bins) in enumerate((("EX2", 127, 5), ("RCP", 129, 25))):
        different = 0
        for start in range(0, 1 << 23, 1 << 19):
            mantissa = torch.arange(start, start + (1 << 19), dtype=torch.int32)
            inputs = ((exp + mantissa % bins) << 23) | mantissa
            expected = torch.empty_like(inputs)
            cpu(inputs.data_ptr(), expected.data_ptr(), inputs.numel(), op)
            x = inputs.to(device)
            out = torch.empty_like(x)
            dev(x.data_ptr(), out.data_ptr(), tables.data_ptr(), x.numel(), op, stream)
            different += int((out.cpu() != expected).sum().item())
        print(json.dumps({"primitive": name, "count": 1 << 23, "different": different}), flush=True)
        assert different == 0, name
