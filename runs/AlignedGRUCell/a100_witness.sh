#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PYTHON'
"""Shared bounded witness. CPU creates identical dyadic operands on each server."""
import hashlib
import json

import torch


def controlled(rows):
    def make(shape, key):
        n = 1
        for v in shape:
            n *= v
        x = torch.arange(n, dtype=torch.int64)
        v = (((x * (53+key*12) + (x//67)*(173+key*7) + (x//1031)*193 + key*113) % 2047)-1023)
        return (v.to(torch.float32) * (2.0**(-10 if key <= 3 else -13))).reshape(shape)
    return [make(s,k) for k,s in enumerate([(rows,192),(rows,192),(rows,64),(192,),(192,),(rows,64)],1)]


def native(args, dy):
    leaves = tuple(t.detach().requires_grad_() for t in args)
    out, saved = torch.ops.aten._thnn_fused_gru_cell(*leaves)
    gradients = torch.autograd.grad(out, leaves, dy)
    return (out.detach(), saved.detach() if saved is not None else None, *gradients)


def fingerprint(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def compact(seq):
    result = []
    for t in seq:
        flat = t.detach().cpu().flatten()
        idx = torch.linspace(0, len(flat)-1, 32, dtype=torch.long)
        result.append(dict(sha=fingerprint(flat), points=flat[idx].tolist()))
    return result


if __name__ == "__main__":
    from torch.profiler import profile, ProfilerActivity
    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    print("ALIGNED_GRU_A100_BEGIN", flush=True)
    for n in (800,16000,5207):
        operands = controlled(n)
        values = [t.cuda() for t in operands]
        assert all(t.is_contiguous() and t.dtype == torch.float32 for t in values)
        inputs = [fingerprint(t) for t in values]
        assert inputs == [fingerprint(t) for t in operands]
        native(values[:5],values[5])
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            outputs = native(values[:5],values[5])
            torch.cuda.synchronize()
        assert outputs[1].shape == (n,320)
        assert all(t.is_cuda and t.dtype == torch.float32 and torch.isfinite(t).all() for t in outputs)
        kernels = sorted({e.name for e in prof.events() if str(e.device_type).endswith(".CUDA")})
        # Preserve the real symbols. The fused dispatch and trace are separate evidence.
        print(json.dumps(dict(rows=n, evidence="PyTorch CUDA fused cell",
             device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
             kernels=kernels, inputs=inputs, outputs=compact(outputs))),flush=True)
    print("ALIGNED_GRU_A100_END", flush=True)
PYTHON
