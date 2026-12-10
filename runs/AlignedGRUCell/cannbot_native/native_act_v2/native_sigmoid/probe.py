"""Paired activation/cell test using only locally reconstructed inputs."""
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch_npu
from forward_witness import compact, controlled, fingerprint
from vjp_witness import launch_npu, operand_identity, operands


def load(name):
    folder = Path(name).resolve()
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(name, folder / "cell.py")
    cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell)
    return cell


def evaluate(cell, inputs):
    y, saved = cell.forward(*inputs[:5])
    return y, saved, *cell.backward(inputs[5], saved)


assert torch_npu.__version__ == "2.10.0.post4"
torch.npu.set_device(0)
torch.set_num_threads(1)
assert "950PR" in torch.npu.get_device_name(0)
print("GRU_NATIVE_SIGMOID_NPU_BEGIN", torch.npu.get_device_name(0), flush=True)
cells = [load(name) for name in ("full_tanh", "native_sigmoid")]
for rows in (800, 16000, 5207):
    inputs = [value.npu() for value in controlled(rows)]
    row = {"rows": rows, "inputs": [fingerprint(value) for value in inputs], "paths": {}}
    coords = [k * (rows * 64 - 1) // 31 for k in range(32)]
    for cell in cells:
        values = evaluate(cell, inputs)
        assert all(torch.isfinite(value).all().item() for value in values)
        saved = values[1].view(rows, 5, 64)
        states = [saved[:, slot].contiguous().view(torch.int32).flatten()[coords].tolist() for slot in (0, 1, 2)]
        states.append(values[0].view(torch.int32).flatten()[coords].tolist())
        row["paths"][cell.__name__] = {"outputs": compact(values), "gate_bits": states}
        for _ in range(3):
            evaluate(cell, inputs)
    torch.npu.synchronize()
    samples = {cell.__name__: [] for cell in cells}
    for trial in range(12):
        for cell in (cells if trial % 2 == 0 else cells[::-1]):
            start = time.perf_counter_ns()
            evaluate(cell, inputs)
            torch.npu.synchronize()
            samples[cell.__name__].append((time.perf_counter_ns() - start) / 1000)
    for name, times in samples.items():
        row["paths"][name]["fwd_bwd_us"] = statistics.median(times)
    print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)

saved, dy = operands()
identity = operand_identity(saved, dy)
saved_dev = torch.frombuffer(saved, dtype=torch.float32).view(800, 320).npu()
dy_dev = torch.frombuffer(dy, dtype=torch.float32).view(800, 64).npu()
from vjp_witness import NAMES, compact as compact_vjp
out, dispatch = launch_npu(torch, dy_dev, saved_dev, Path("native_sigmoid/cell.py"))
print(json.dumps({"backend": "npu", "inputs": identity, "dispatch": dispatch,
                  "outputs": dict(zip(NAMES, [compact_vjp(torch, x) for x in out]))}), flush=True)
print("GRU_NATIVE_SIGMOID_NPU_END", flush=True)
