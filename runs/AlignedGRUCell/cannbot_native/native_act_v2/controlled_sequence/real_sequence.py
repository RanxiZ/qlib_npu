"""Finite three-arm real-batch check. Uses the frozen two-step harness."""
import copy
import hashlib
import importlib.util
from itertools import islice
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F

import real_steps as harness
from l1_recurrent_fp32 import mixed_fused_layer as revised

BASELINE = harness.mixed_fused_layer
ROOT = Path("/workspace/gru_alignment/native_bias.cILeeL/share_native_act_v2.Q4bNbi")


def read_cell():
    manifest = ROOT / "manifest.json"
    assert harness.sha(manifest.read_bytes()) == "73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce"
    spec = json.loads(manifest.read_text())
    for name, sha in spec["files"].items():
        assert Path(name).name == name and harness.sha((ROOT / name).read_bytes()) == sha
    entry = importlib.util.spec_from_file_location("l1_aligned_cell", ROOT / spec["wrapper"])
    mod = importlib.util.module_from_spec(entry)
    entry.loader.exec_module(mod)
    return mod.AlignedGRUCell


def emit(tag, **info):
    print("RESULT", tag, json.dumps(info, allow_nan=False, separators=(",", ":")), flush=True)


def record(t):
    t = t.detach().cpu().contiguous()
    assert bool(t.isfinite().all())
    return t


def stats(a, b):
    z = (b.double() - a.double()).abs().flatten()
    rank = (99 * z.numel() + 99) // 100
    return dict(rms=float(z.square().mean().sqrt()), mae=float(z.mean()),
                p99=float(z.kthvalue(rank).values), max_abs=float(z.max()))


def layer(model, arm, cell, capture=None):
    def invoke(x, wi, wh, bi, bh):
        impl = BASELINE if arm == "A" else revised
        if capture is None or wi.shape[1] == 20:
            return impl(x, wi, wh, bi, bh)
        original = F.linear

        def watched(a, w, *args, **kwargs):
            t = original(a, w, *args, **kwargs)
            if w is wh:
                capture.append((bool(torch.npu.matmul.allow_hf32), a, t))
            return t

        with patch.object(F, "linear", watched):
            return impl(x, wi, wh, bi, bh)
    return invoke


def fixed_vjp(model, batch, arm, cell, witness):
    x = batch[0][:, :, :-1].to(model.device).float().requires_grad_(True)
    z = torch.arange(800*20*64, dtype=torch.int64)
    u = (((z*1543 + z//47*617 + 31) % 2047 - 1023).float() * 2**-15).reshape(800,20,64)
    assert harness.digest(x) == witness["batch"] and harness.digest(u) == witness["dY"]
    rnn = model.GRU_model.rnn
    params = dict(rnn.named_parameters())
    capture = []
    run = layer(model, arm, cell, capture)
    op = torch.ops.aten._thnn_fused_gru_cell
    def dispatch(*args):
        return (cell.apply(*args), None) if arm == "C" else op(*args)
    with patch.object(torch.ops.aten, "_thnn_fused_gru_cell", dispatch):
        lo = run(x, *[getattr(rnn, f"{k}_l0") for k in ("weight_ih","weight_hh","bias_ih","bias_hh")])
        hi = run(lo, *[getattr(rnn, f"{k}_l1") for k in ("weight_ih","weight_hh","bias_ih","bias_hh")])
    assert len(capture) == 20 and all(p == (arm == "A") for p, _, _ in capture)
    y = [v for _, _, v in capture]
    grad = torch.autograd.grad(hi, [x, lo, *params.values(), *y], u.to(x.device))
    projection = torch.stack(y, 1)
    projection_grad = torch.stack(grad[2+len(params):], 1)
    # An additional local linear VJP holds this arm's actual H and upstream fixed.
    state = torch.cat([a.detach() for _, a, _ in capture]).requires_grad_(True)
    weight = params["weight_hh_l1"].detach().requires_grad_(True)
    g = projection_grad.detach().transpose(0, 1).reshape(-1, 192)
    # Separate all-time projection probe only. Autograd uses the original NPU backward policy.
    previous = torch.npu.matmul.allow_hf32
    try:
        torch.npu.matmul.allow_hf32 = arm == "A"
        linear = F.linear(state, weight)
    finally:
        torch.npu.matmul.allow_hf32 = previous
    dh, dw = torch.autograd.grad(linear, [state, weight], g)
    out = {"sequence": hi, "final": torch.stack((lo[:, -1], hi[:, -1])),
           "layer0": lo, "dX": grad[0], "layer1_input_grad": grad[1],
           "l1_recurrent_history": state, "l1_recurrent_projection": projection,
           "l1_recurrent_upstream": projection_grad, "l1_projection_only_input_grad": dh,
           "l1_projection_only_weight_grad": dw,
           **{f"d.{k}": v for k, v in zip(params, grad[2:])}}
    return {k: record(v) for k, v in out.items()}


def main():
    assert os.environ["MODEL_DEVICE_QUEUE_OWNER"] == "GRU"
    assert not torch.npu.matmul.allow_hf32
    cell = read_cell()
    witness = json.loads(Path("a100_points.json").read_text())
    frozen = harness.load_frozen_model()
    assert harness.sha(harness.CONFIG.read_bytes()) == "26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5"
    assert harness.sha(Path(harness.inspect.getfile(harness.npu_rnn.gru_layer_forward)).read_bytes()) == "c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb"
    conf = harness.YAML(typ="safe").load(harness.CONFIG)
    harness.qlib.init(**conf["qlib_init"])
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    model = harness.init_instance_by_config(conf["task"]["model"])
    dataset = harness.init_instance_by_config(conf["task"]["dataset"])
    assert type(model) is frozen and model.seed == 20261123 and model.batch_size == 800
    train_epoch = type(model).train_epoch

    def audit(loader):
        arms = {}
        for arm in "ABC":
            m = object.__new__(type(model))
            vars(m).update(vars(model))
            m.GRU_model = copy.deepcopy(model.GRU_model)
            m.train_optimizer = torch.optim.Adam(m.GRU_model.parameters(), **model.train_optimizer.defaults)
            assert harness.initial(m.GRU_model) == harness.INITIAL and not m.train_optimizer.state
            arms[arm] = m
        for step, batch in enumerate(islice(loader, 2), 1):
            batch_sha = harness.digest(batch[0][:,:,:-1].float().contiguous())
            assert batch_sha == (harness.FIRST_BATCH if step == 1 else
                                 "d1e00e1d7ac400d361d65de4f9d743f3017360191274e466b5a1b35f1c9796ba")
            start_rng = harness.rng()
            if step == 1:
                seq = {}
                for arm, m in arms.items():
                    harness.set_rng(start_rng)
                    m.GRU_model.train().to(m.device)
                    seq[arm] = fixed_vjp(m, batch, arm, cell, witness)
                    for key, t in seq[arm].items():
                        v = witness["tensors"].get(key)
                        fields = dict(arm=arm, name=key, sha=harness.digest(t), shape=list(t.shape))
                        if v:
                            fields.update(indices=v["indices"], a100=v["values"],
                                          npu=t.flatten()[v["indices"]].tolist())
                        emit("fixed_vjp", **fields)
                for arm in "BC":
                    emit("fixed_vjp_pair", pair="A"+arm, tensors={
                        k: stats(seq["A"][k], seq[arm][k]) for k in seq["A"]})
                assert torch.equal(seq["A"]["layer0"], seq["B"]["layer0"])
                del seq
            states = {}
            for arm, m in arms.items():
                harness.set_rng(start_rng)
                use = BASELINE if arm == "A" else revised
                if arm == "C":
                    def override(*args):
                        return cell.apply(*args), None
                    with patch.object(harness, "mixed_fused_layer", use), \
                         patch.object(harness, "cell_override", override):
                        values, seconds, adam = harness.step(m, batch, 1, train_epoch)
                else:
                    with patch.object(harness, "mixed_fused_layer", use):
                        values, seconds, adam = harness.step(m, batch, 0, train_epoch)
                assert len(adam) == 10 and set(adam.values()) == {step}
                if arm == "A":
                    after_rng = harness.rng()
                else:
                    assert harness.same_rng(after_rng, harness.rng())
                states[arm] = {k: record(v) for k, v in values.items()}
                emit("step", number=step, arm=arm, seconds=seconds, features=batch_sha,
                     adam=adam, rng_equal=True, hashes={k:harness.digest(t) for k,t in states[arm].items()})
            for arm in "BC":
                emit("step_pair", number=step, pair="A"+arm,
                     tensors={k:stats(states["A"][k], states[arm][k]) for k in states["A"]})
        assert step == 2
        emit("complete", updates_per_arm=2)
        raise harness.TwoStepsComplete
    model.train_epoch = audit
    try:
        model.fit(dataset)
    except harness.TwoStepsComplete:
        return
    raise RuntimeError("Requested two-step boundary not reached")


if __name__ == "__main__":
    main()
