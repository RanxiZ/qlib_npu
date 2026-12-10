"""Run via the existing ALSTM 950PR revision host and its shared FIFO."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import json
import os
import sys
import time

from run_revision import HERE, digest, load_cell, read_revision
from rna_training_path import compare_paths
from l1_input_rna import l1_training_projection


def check_projection(step, device, cell):
    import struct
    from fractions import Fraction

    def value(bits):
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    rows = json.loads(Path(__file__).with_name("expected.json").read_text())["rows"][:8]
    torch = step.torch
    x = torch.zeros((800, 20, 64), dtype=torch.float32, device=device)
    weight = torch.zeros((192, 64), dtype=torch.float32, device=device)
    for row in rows:
        n = row["row"]
        x[n, 0, 0] = value(row["x_bits"])
        weight[128 + n, 0] = value(row["w_bits"])
    before = step.F.linear(x, weight)
    after = l1_training_projection(x, weight)
    zeros_g = before.new_zeros((800, 192))
    zeros_h = before.new_zeros((800, 64))
    zeros_b = before.new_zeros(192)
    before_h = cell.AlignedGRUCell.apply(before[:, 0].contiguous(), zeros_g, zeros_h, zeros_b, zeros_b)
    after_h = cell.AlignedGRUCell.apply(after[:, 0].contiguous(), zeros_g, zeros_h, zeros_b, zeros_b)
    result = []
    for row in rows:
        n = row["row"]
        a0_rna = float(Fraction(row["logits"]["RNA"]))
        actual = after[n, 0, 128 + n].item()
        result.append(dict(row=n, affine_rna_reference=a0_rna, fp32=before[n, 0, 128 + n].item(),
                           rna=actual, signed_error=actual - a0_rna,
                           fp32_gate_output=before_h[n, n].item(), rna_gate_output=after_h[n, n].item()))
    print("RNA_PROJECTION_WITNESS", json.dumps(result), flush=True)
    if any(row["signed_error"] for row in result):
        raise RuntimeError("RNA projection did not reproduce the finite dyadic affine witnesses")


def run_two(step, model, loader, cell):
    torch = step.torch
    contract = json.loads((HERE / "host_contract.json").read_text())["system"]
    iterator = iter(loader)
    batches = [next(iterator), next(iterator)]
    del iterator
    hashes = [[step.fingerprint(value) for value in batch] for batch in batches]
    initial = model.ALSTM_model
    parts = {k: {n: [str(v.dtype), list(v.shape), step.fingerprint(v)] for n, v in seq}
             for k, seq in (("parameters", initial.named_parameters()), ("buffers", initial.named_buffers()))}
    init = step.sha(json.dumps(parts, sort_keys=True).encode())
    assert hashes == contract["batch_sha"] and init == contract["init"]
    assert model.seed == 20261123 and not model.train_optimizer.state
    assert type(model.train_optimizer) is torch.optim.Adam
    batches = [tuple(value.to(model.device) for value in batch) for batch in batches]
    rng = torch.get_rng_state(), torch.npu.get_rng_state(model.device)
    assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    check_projection(step, model.device, cell)
    histories = {}
    for arm in ("mspec07", "nativeact_v2", "l1_input_rna"):
        net = deepcopy(initial)
        optimizer = torch.optim.Adam(net.parameters(), **model.train_optimizer.defaults)
        torch.set_rng_state(rng[0])
        torch.npu.set_rng_state(rng[1], model.device)
        data = []
        for i, batch in enumerate(batches, 1):
            start = time.monotonic()
            outcome = step.full_step(model, net, optimizer, batch, arm, audit=True)
            elapsed = time.monotonic() - start
            assert sum(name.startswith("grad.before.") for name in outcome) == 15
            assert sum(name.startswith("grad.after.") for name in outcome) == 15
            updates = [v.item() for k, v in outcome.items() if k.startswith("adam.step.")]
            assert len(updates) == 15 and all(v == i for v in updates)
            outcome["rng.cpu"] = torch.get_rng_state().cpu().clone()
            outcome["rng.npu"] = torch.npu.get_rng_state(model.device).cpu().clone()
            data.append(outcome)
            print("RNA_SYSTEM_STEP", json.dumps(dict(
                arm=arm, update=i, loss=outcome["loss"].item(), audited_wall_seconds=elapsed,
                shapes={k:list(outcome[k].shape) for k in ("prediction", "gru0.H", "gru1.H", "grad.gru0.input")},
                first_raw={k:v.flatten()[0].item() for k,v in outcome.items()
                           if k in ("prediction", "gru0.H", "gru1.H", "grad.gru0.input")
                           or k.startswith("grad.before.")},
                sha={k:step.fingerprint(v) for k,v in outcome.items()})), flush=True)
        histories[arm] = data
    output = Path("rna_system_local.pt")
    with output.open("xb") as handle:
        torch.save(histories, handle)
    assert not model.train_optimizer.state and not torch.npu.matmul.allow_hf32
    for reference in ("mspec07", "nativeact_v2"):
        records = []
        for after, before in zip(histories["l1_input_rna"], histories[reference]):
            assert after.keys() == before.keys()
            records.append(dict(metrics={k: step.stats(after[k], before[k]) for k in after if not k.startswith("rng.")},
                                loss_values=[before["loss"].item(), after["loss"].item()],
                                rng_equal={k: torch.equal(after[k], before[k]) for k in ("rng.cpu", "rng.npu")}))
        print("RNA_SYSTEM_COMPARE", json.dumps(dict(reference=reference, steps=records)), flush=True)
    raise step.StopBeforeUpdate()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("manifest_sha")
    args = parser.parse_args()
    if os.environ.get("MODEL_DEVICE_QUEUE_OWNER") != "ALSTM":
        raise SystemExit("ALSTM 950PR requires the shared FIFO lease")
    import train_step as step

    manifest = read_revision(args.manifest, args.manifest_sha)
    assert args.manifest_sha == "73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce"
    assert digest(Path(step.npu_rnn.__file__)) == "c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb"
    assert digest(Path(step.model_module.__file__)) == "24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897"
    assert step.sha(step.CFG.read_bytes()) == "5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601"
    cell = load_cell(args.manifest.parent / manifest["wrapper"], "shared_gru_revision")
    step.model_module.ALSTM.train_epoch = lambda model, loader: run_two(step, model, loader, cell)
    sys.argv = ["qrun", str(step.CFG)]
    with compare_paths(step, cell):
        try:
            step.cli.run()
        except step.StopBeforeUpdate:
            print("RNA_SYSTEM_COMPLETE", flush=True)
            return
    raise RuntimeError("Frozen ALSTM regression did not reach the two-update scope")


if __name__ == "__main__":
    main()
