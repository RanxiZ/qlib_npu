"""Validate the proposed reduction on the three existing ATen CUDA receipt shapes."""
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch_npu
from forward_witness import compact, controlled, fingerprint

sys.path.insert(0, str(Path("native_bias").resolve()))
import cell

assert torch_npu.__version__ == "2.10.0.post4"
torch.npu.set_device(0)
torch.set_num_threads(1)
assert "950PR" in torch.npu.get_device_name(0)

refs = json.loads(Path("a100_hashes.json").read_text())
print("GRU_NATIVE_BIAS_BEGIN", flush=True)
accepted = False
for n in (800, 16000, 5207):
    args = [x.npu() for x in controlled(n)]
    inputs = [fingerprint(x) for x in args]
    y, workspace = cell.forward(*args[:5])
    outputs = (y, workspace, *cell.backward(args[5], workspace))
    assert all(torch.isfinite(x).all().item() for x in outputs)
    observed = compact(outputs)
    expected = refs[str(n)]
    assert inputs == expected["inputs"]
    same = [got["sha"] == ref for got, ref in zip(observed, expected["outputs"])]
    # The A100 and NPU have identical complete reduction inputs.
    assert all(same[:5])
    if n == 800:
        accepted = all(same)
    timing = []
    for _ in range(12):
        start = time.perf_counter_ns()
        cell.backward(args[5], workspace)
        torch.npu.synchronize()
        timing.append((time.perf_counter_ns() - start) / 1000)
    print(json.dumps({"rows": n, "inputs": inputs, "outputs": observed, "same": same,
                      "backward_us": statistics.median(timing)}, separators=(",", ":")), flush=True)
print("GRU_NATIVE_BIAS_END", "B800_PASS" if accepted else "B800_FAIL", flush=True)
raise SystemExit(0 if accepted else 3)
