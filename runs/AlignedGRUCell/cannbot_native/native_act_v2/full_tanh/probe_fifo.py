"""Compare two cell builds with local deterministic operands on Ascend."""
import ctypes
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import struct
import time

import torch
import torch_npu
from witness import controlled, fingerprint, compact


def load(folder):
    sys.path.append(str(Path(folder).resolve()))
    spec = importlib.util.spec_from_file_location(folder, Path(folder) / "cell.py")
    cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell)
    return cell


def run(cell, operands, backward):
    y, saved = cell.forward(*operands[:5])
    return (y, *cell.backward(operands[5], saved)) if backward else (y, saved)


def timed(cell, operands, backward):
    start = time.perf_counter_ns()
    run(cell, operands, backward)
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / 1000


def raw_bits(value):
    return struct.unpack("<i", struct.pack("<f", value))[0]


def fixed_arguments(baseline, candidates, operands):
    i, _, h, bi, _, _ = operands
    _, saved = baseline.forward(*operands[:5])
    r, _, _, _, hn = saved.reshape(-1, 5, 64).unbind(1)
    coords = [k * 51199 // 31 for k in range(32)]
    fma = ctypes.CDLL("libm.so.6").fmaf
    fma.argtypes = [ctypes.c_float] * 3
    fma.restype = ctypes.c_float
    inp = (i[:, 128:] + bi[128:]).flatten()[coords].tolist()
    args = [fma(a, b, c) for a, b, c in zip(r.flatten()[coords].tolist(),
                                           hn.flatten()[coords].tolist(), inp)]
    x = i.new_zeros((1, 192))
    x[0, 128:160] = torch.tensor(args, dtype=torch.float32, device=i.device)
    dummy = (x, torch.zeros_like(x), torch.zeros_like(h[:1]),
             torch.zeros_like(bi), torch.zeros_like(bi))
    values = [cell.forward(*dummy)[1][0, 128:160].tolist() for cell in (baseline, *candidates)]
    return [dict(coordinate=c, input_bits=raw_bits(a), old_bits=raw_bits(o),
                 small_bits=raw_bits(s), output_bits=raw_bits(n))
            for c, a, o, s, n in zip(coords, args, *values)]


assert torch_npu.__version__ == "2.10.0.post4"
torch.npu.set_device(0)
torch.set_num_threads(1)
assert "950PR" in torch.npu.get_device_name(0)
print("GRU_FULL_TANH_NPU_BEGIN", torch.npu.get_device_name(0), flush=True)
cells = [load(name) for name in ("old", "small_tanh", "full_tanh")]
from check_primitives import check_primitives
check_primitives()
for rows in (800, 16000, 5207):
    operands = [x.npu() for x in controlled(rows)]
    results = {
        "rows": rows,
        "inputs": [fingerprint(x) for x in operands],
        "paths": {},
    }
    for cell in cells:
        y, saved = run(cell, operands, False)
        outputs = (y, *cell.backward(operands[5], saved))
        assert y.shape == (rows, 64) and saved.shape == (rows, 320)
        assert all(torch.isfinite(x).all().item() for x in outputs)
        results["paths"][cell.__name__] = {"outputs": compact(outputs), "saved": fingerprint(saved)}
    for backward in (False, True):
        for cell in cells:
            for _ in range(4):
                run(cell, operands, backward)
        torch.npu.synchronize()
        measurements = [[] for cell in cells]
        for trial in range(12):
            for k in ((trial + offset) % len(cells) for offset in range(len(cells))):
                measurements[k].append(timed(cells[k], operands, backward))
        for cell, values in zip(cells, measurements):
            results["paths"][cell.__name__]["fwd_bwd_us" if backward else "fwd_us"] = statistics.median(values)
    if rows == 800:
        results["fixed_arguments"] = fixed_arguments(cells[0], cells[1:], operands)
    print(json.dumps(results, separators=(",", ":")), flush=True)
print("GRU_FULL_TANH_NPU_END", flush=True)
