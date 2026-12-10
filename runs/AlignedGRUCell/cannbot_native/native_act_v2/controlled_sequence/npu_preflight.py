"""Compare the actual L1 recurrent projection with the approved A100 midpoint witness."""
import json
import os
import time

import torch
import torch_npu  # Registers the NPU backend.
from torch.nn import functional as F

from l1_recurrent_fp32 import mixed_fused_layer


def emit(event, **kwargs):
    print("RESULT", event, json.dumps(kwargs, allow_nan=False), flush=True)


def witness():
    mid = [1.0, 1.0 + 2**-11 - 2**-23, 1.0 + 2**-11, 1.0 + 2**-11 + 2**-23, 1.0 + 2**-10]
    h = torch.zeros(800, 64)
    w = torch.zeros(192, 64)
    h[:5, 20] = torch.tensor(mid)
    h[:, 21:24] = 1
    w[128, 20:22] = torch.tensor([2.0, -2.0])
    for k, x in enumerate(mid):
        w[129 + k, 22:24] = torch.tensor([2*x, -2.0])
    h, w = h.npu(), w.npu()
    gates = torch.zeros(800, 192, device="npu")
    bias = torch.zeros(192, device="npu")
    with open("witness.json") as f:
        ref = torch.tensor(json.load(f), dtype=torch.float32).double()
    results = {}
    for permit in (True, False):
        previous = torch.npu.matmul.allow_hf32
        try:
            torch.npu.matmul.allow_hf32 = permit
            projection = F.linear(h, w)
            torch.npu.matmul.allow_hf32 = previous
            y, _ = torch.ops.aten._thnn_fused_gru_cell(gates, projection, h, bias, bias)
        finally:
            torch.npu.matmul.allow_hf32 = previous
        panel = y[:5, :6].detach().cpu()
        diff = panel.double() - ref
        label = "HF32" if permit else "FP32"
        results[label] = float(diff.square().mean().sqrt())
        emit("midpoint", policy=label, rms=results[label], maximum=float(diff.abs().max()),
             projection=projection[:5, 128:134].detach().cpu().tolist(), output=panel.tolist())
    assert results["FP32"] < results["HF32"], "No positive controlled device witness"


def sequence():
    torch.manual_seed(20261123)
    model = torch.nn.GRU(20, 64, num_layers=2, batch_first=True).npu()
    model.train()
    x = (torch.randn(800, 20, 20) / 4).npu().requires_grad_()
    torch.npu.synchronize()
    start = time.monotonic()
    l0 = mixed_fused_layer(x, model.weight_ih_l0, model.weight_hh_l0, model.bias_ih_l0, model.bias_hh_l0)
    l1 = mixed_fused_layer(l0, model.weight_ih_l1, model.weight_hh_l1, model.bias_ih_l1, model.bias_hh_l1)
    u = torch.full_like(l1, 2.0 ** -15)
    grads = torch.autograd.grad(l1, (x, l0, *model.parameters()), u)
    torch.npu.synchronize()
    seconds = time.monotonic() - start
    assert l0.shape == l1.shape == (800, 20, 64) and l1.dtype == torch.float32
    assert all(bool(g.isfinite().all()) and bool(g.count_nonzero()) for g in (l0, l1, *grads))
    assert not torch.npu.matmul.allow_hf32
    emit("synthetic_sequence", seconds=seconds, layer_shape=list(l1.shape),
         grad_shapes=[list(g.shape) for g in grads], opt_updates=0)


if __name__ == "__main__":
    assert os.environ.get("MODEL_DEVICE_QUEUE_OWNER") == "GRU"
    assert not torch.npu.matmul.allow_hf32
    witness()
    sequence()
