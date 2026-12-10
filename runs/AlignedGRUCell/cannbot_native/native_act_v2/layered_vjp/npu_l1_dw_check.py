"""One FIFO task: fixed-operand tests, complete VJP, two Adam updates."""
import copy
import importlib.util
from itertools import islice
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F

import real_sequence as archived
import real_steps as harness
from l1_dw_integration import rna_dw, run_layer, time_major
from l1_dw_rna import _tf32_rna, l1_dw

PARAMS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
SECOND_BATCH = "d1e00e1d7ac400d361d65de4f9d743f3017360191274e466b5a1b35f1c9796ba"
emit = archived.emit
stats = archived.stats


def references(path):
    return json.loads(Path(path).read_text())


def compact(tensor, sample):
    result = harness.digest(tensor)
    info = dict(sha=result, shape=list(tensor.shape))
    if sample is not None:
        vals = tensor.detach().cpu().flatten()[sample["indices"]]
        a100 = torch.tensor(sample["values"], dtype=torch.float64)
        info.update(indices=sample["indices"], npu=vals.tolist(), a100=sample["values"],
                    sample_error=stats(a100, vals))
    return info


def sequence(m, batch, implementation, witness, capture=None, cell=None):
    rnn = m.GRU_model.rnn
    named = dict(rnn.named_parameters())
    x = batch[0][:, :, :-1].to(m.device).float().requires_grad_()
    z = torch.arange(800 * 20 * 64, dtype=torch.int64)
    u = (((z * 1543 + z // 47 * 617 + 31) % 2047 - 1023).float() * 2**-15).reshape(800, 20, 64)
    assert harness.digest(x) == witness["batch"] and harness.digest(u) == witness["dY"]

    def project(a, w, *args, **kwargs):
        out = linear(a, w, *args, **kwargs)
        if capture is not None:
            for name in ("ih", "hh"):
                if w is named[f"weight_{name}_l1"]:
                    capture[name].append((a.detach(), out))
        return out

    linear = F.linear
    ops = torch.ops.aten
    fused = ops._thnn_fused_gru_cell
    with patch.object(F, "linear", project), patch.object(
        ops, "_thnn_fused_gru_cell", fused if cell is None else lambda *a: (cell.apply(*a), None)
    ):
        lo = implementation(x, *(named[f"{k}_l0"] for k in PARAMS))
        hi = implementation(lo, *(named[f"{k}_l1"] for k in PARAMS))

    extra = [] if capture is None else [y for name in ("ih", "hh") for _, y in capture[name]]
    grads = torch.autograd.grad(hi, (x, *named.values(), *extra), u.to(x.device))
    if capture is not None:
        assert len(capture["ih"]) == 1 and len(capture["hh"]) == 20
        capture["ih"] = (time_major(capture["ih"][0][0]), time_major(grads[9]))
        capture["hh"] = (torch.cat([a for a, _ in capture["hh"]]), torch.cat(grads[10:]))
    return dict(sequence=hi, final=torch.stack((lo[:, -1], hi[:, -1])), dX=grads[0],
                **{f"d.{key}": value for key, value in zip(named, grads[1:])})


def timed_candidate(source, gate, calc):
    calc(source, gate)
    torch.npu.synchronize()
    start = time.perf_counter()
    value = calc(source, gate)
    torch.npu.synchronize()
    return value, time.perf_counter() - start


def controlled_fixture(rows, device):
    source = torch.zeros(16000, 64)
    gate = torch.zeros(16000, 192)
    mid = 1 + 2**-11
    values = [1., mid - 2**-23, mid, mid + 2**-23, 1 + 2**-10]
    signed = values + [-v for v in values]
    for i, value in enumerate(signed):
        source[i, 1], gate[i, 128 + i] = value, .25
        source[10 + i, 1], gate[10 + i, 138 + i] = 1., value
    phases = ((0, 6, 19), (0, 6, 19), (0, 6, 19), (2, 9, 17))
    for k, (phase, row) in enumerate(zip(phases, rows[20:]), 20):
        for t, term in zip(phase, row["terms_hh"]):
            at = 800 * t + k
            source[at, 1], gate[at, 128 + k] = 2**-t, term * 2**t
    return source.to(device), gate.to(device)


def report_control(rows, device, compute):
    source, gate = controlled_fixture(rows, device)
    for name, factor in (("ih", 2), ("hh", 1)):
        expected = torch.tensor([r["observed_" + name] for r in rows], dtype=torch.float64)
        for arm, impl in (("FP32", lambda s, g: l1_dw(s, g, convert=False)), ("RNA", compute)):
            val, seconds = timed_candidate(source, gate * factor, impl)
            actual = val.detach().cpu()[128:152, 1]
            emit("controlled_dw", projection=name, arm=arm, seconds=seconds,
                 single=stats(expected[:20], actual[:20]), across_time=stats(expected[20:], actual[20:]),
                 native=expected.tolist(), observed=actual.tolist(), sha=harness.digest(val))


def preflight():
    root = Path.cwd()
    if root != Path(__file__).resolve().parent:
        raise RuntimeError("Launch from the deployed source directory")
    harness.load_frozen_model()
    assert harness.sha(harness.CONFIG.read_bytes()) == "26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5"
    assert harness.sha(Path(harness.inspect.getfile(harness.npu_rnn.gru_layer_forward)).read_bytes()) == "c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb"
    cell = archived.read_cell()
    if Path("cannbot_reg/wrapper.py").exists():
        generated_module("wrapper")
        generated_module("host_check")
    from cpu_smoke import main as smoke
    smoke()
    emit("preflight", python=sys.executable, torch=torch.__version__, cwd=str(root), native_cell=cell.__name__)



def generated_module(name):
    source = Path("cannbot_reg", f"{name}.py").resolve()
    spec = importlib.util.spec_from_file_location(f"gru_reg_{name}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def use_cannbot(device):
    lib = os.getenv("GRU_L1_RNA_LIBRARY")
    if not lib:
        emit("active_backend", kind="mature_rna")
        return rna_dw
    op = generated_module("wrapper")
    host_case = generated_module("host_check")
    binary = op.load_library(lib)
    words = torch.tensor(host_case.words(), dtype=torch.int64).to(torch.int32)
    source, gate = [
        words.repeat((16000 * width + words.numel() - 1) // words.numel())
        [:16000 * width].reshape(16000, width).view(torch.float32)
        for width in (64, 192)
    ]
    output = op.pack(source.to(device), gate.to(device))
    for original, packed in zip((source, gate), output):
        torch.testing.assert_close(_tf32_rna(original).view(torch.int32),
                                   packed.cpu().view(torch.int32), rtol=0, atol=0)
    emit("active_backend", kind="cannbot_reg", pack_bits_verified=True,
         binary_sha=harness.sha(binary.read_bytes()),
         source_sha=harness.sha(Path("cannbot_reg/l1_dw_rna_reg.asc").read_bytes()))
    return op.l1_dw


def main():
    assert os.environ["MODEL_DEVICE_QUEUE_OWNER"] == "GRU"
    config = harness.YAML(typ="safe").load(harness.CONFIG)
    cls = harness.load_frozen_model()
    harness.qlib.init(**config["qlib_init"])
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    model = harness.init_instance_by_config(config["task"]["model"])
    assert type(model) is cls and model.seed == 20261123 and model.batch_size == 800
    data = harness.init_instance_by_config(config["task"]["dataset"])
    base = archived.BASELINE
    cell = archived.read_cell()
    witness = references("a100_points.json")
    controlled = references("a100_control_summary.json")
    assert controlled["carrier_valid"] and controlled["l0_final_valid"]
    epoch = cls.train_epoch

    def audit(loader):
        compute = use_cannbot(model.device)
        layers = {
            "A": base,
            "C": lambda *a: run_layer(*a, baseline=base, compute=compute),
            "D": lambda *a: run_layer(*a, baseline=base, compute=compute, cell=cell),
        }
        arms = {}
        for label in layers:
            m = object.__new__(type(model))
            vars(m).update(vars(model))
            m.GRU_model = copy.deepcopy(model.GRU_model)
            m.train_optimizer = torch.optim.Adam(m.GRU_model.parameters(), **model.train_optimizer.defaults)
            assert harness.initial(m.GRU_model) == harness.INITIAL and not m.train_optimizer.state
            arms[label] = m

        for n, batch in enumerate(islice(loader, 2), 1):
            fingerprint = harness.digest(batch[0][:, :, :-1].float().contiguous())
            assert fingerprint == (harness.FIRST_BATCH if n == 1 else SECOND_BATCH)
            rng = harness.rng()
            if n == 1:
                assert not torch.npu.matmul.allow_hf32
                report_control(controlled["rows"], model.device, compute)
                capture = {"ih": [], "hh": []}
                forward = sequence(arms["A"], batch, base, witness, capture)
                for key, actual in forward.items():
                    emit("sequence_vjp", arm="A", tensor=key,
                         **compact(actual, witness["tensors"].get(key)))
                for proj, (source, adjoint) in capture.items():
                    name = f"d.weight_{proj}_l1"
                    other = witness["tensors"][name]
                    for arm, fn in (("FP32", lambda s, g: l1_dw(s, g, convert=False)), ("RNA", compute)):
                        value, duration = timed_candidate(source, adjoint, fn)
                        info = compact(value, other)
                        if arm == "RNA" and compute is not rna_dw:
                            mature, mature_seconds = timed_candidate(source, adjoint, rna_dw)
                            info.update(mature_seconds=mature_seconds,
                                        pack_vs_mature=stats(mature.cpu(), value.cpu()))
                            torch.testing.assert_close(value, mature, atol=0, rtol=0)
                        emit("fixed_real_dw", arm=arm, projection=proj, seconds=duration,
                             baseline_delta=stats(forward[name].cpu(), value.cpu()), **info)
                for key in ("C", "D"):
                    got = sequence(arms[key], batch, layers[key], witness, cell=cell if key == "D" else None)
                    if key == "C":
                        emit("scope_check", arm="C", delta={
                            tensor: stats(got[tensor].cpu(), forward[tensor].cpu())
                            for tensor in got.keys() - {"d.weight_ih_l1", "d.weight_hh_l1"}
                        })
                    for tensor, actual in got.items():
                        emit("sequence_vjp", arm=key, tensor=tensor,
                             **compact(actual, witness["tensors"].get(tensor)))

            states = {}
            for label, m in arms.items():
                harness.set_rng(rng)
                fn = m.loss_fn
                losses = []

                def loss(*args, **kwargs):
                    result = fn(*args, **kwargs)
                    losses.append(result.detach())
                    return result

                with patch.object(harness, "mixed_fused_layer", layers[label]), \
                     patch.object(harness, "cell_override", lambda *a: (cell.apply(*a), None)), \
                     patch.object(m, "loss_fn", loss):
                    values, seconds, adam = harness.step(m, batch, label == "D", epoch)
                assert len(adam) == 10 and set(adam.values()) == {n} and len(losses) == 1
                if label == "A":
                    state = harness.rng()
                else:
                    assert harness.same_rng(state, harness.rng())
                states[label] = {key: t.detach().cpu().contiguous() for key, t in values.items()}
                states[label]["loss"] = losses[0].cpu()
                emit("update", arm=label, step=n, seconds=seconds, adam=adam,
                     loss=float(losses[0]), digests={k:harness.digest(v) for k,v in states[label].items()})
            for key in ("C", "D"):
                emit("update_pair", arm=key, step=n,
                     delta={k: stats(states["A"][k], value) for k, value in states[key].items()})
        assert n == 2
        emit("complete", updates_per_arm=2, production_updates=0)
        raise harness.TwoStepsComplete

    model.train_epoch = audit
    try:
        model.fit(data)
    except harness.TwoStepsComplete:
        return
    raise RuntimeError("Missing frozen two-batch boundary")


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        preflight()
    elif sys.argv[1:]:
        raise SystemExit("Usage: npu_l1_dw_check.py [--preflight]")
    else:
        main()
