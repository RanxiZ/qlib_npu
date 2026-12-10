"""Judge only the actually observed scopes from the ALSTM RNA FIFO receipt."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("mspec07", "nativeact_v2", "l1_input_rna")


def read_rows(lines, tag):
    prefix = tag + " "
    return [json.loads(s[len(prefix):]) for s in lines if s.startswith(prefix)]


def scalar_error(reference, actual):
    delta = Decimal(str(actual)) - Decimal(str(reference))
    return dict(reference=reference, actual=actual, signed=str(delta), absolute=str(abs(delta)))


def panel(a0, rows):
    native = next(p for p in a0["panel"] if p["layer"] == 1)
    witnesses = {r["row"]: r["actual"] for r in native["rows"] if r["kind"] == "halfway"}
    assert native["same_dispatch"] and len(rows) == len(witnesses) == 8
    stats = {}
    for chosen, key in (("nativeact_v2", "fp32_gate_output"), ("l1_input_rna", "rna_gate_output")):
        paired = [scalar_error(witnesses[r["row"]], r[key]) for r in rows]
        absolute = [float(r["absolute"]) for r in paired]
        stats[chosen] = dict(rows=paired, rms=math.sqrt(sum(v*v for v in absolute)/len(absolute)),
                             maximum=max(absolute))
    return dict(count=8, scope="common synthetic operands; native cuDNN projection and cell outlet vs 950PR gate outlet",
                projection_affine_rows=rows, gate_output=stats)


def real_endpoints(a0, rows):
    vjp = a0["vjp_error"][0]
    names = {"gru1.H": "H", "grad.gru0.input": "dX", "grad.before.net.fc_in.weight": "d_external_weight",
             "grad.before.net.fc_in.bias": "d_external_bias"}
    for layer in (0, 1):
        for key in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            names[f"grad.before.rnn.{key}_l{layer}"] = f"d_{key}_l{layer}"
    compared = {}
    for row in rows:
        if row["update"] != 1:
            continue
        points = {k: scalar_error(vjp[j]["a100_dual_first"], row["first_raw"][k])
                  for k, j in names.items() if k in row["first_raw"]}
        compared[row["arm"]] = dict(first_coordinate=points,
            loss=scalar_error(a0["upstream"][0]["loss"], row["loss"]))
    return dict(scope="real first batch endpoint samples from common initial parameters; real X and U not cross-device identical",
                paired=compared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fifo_log", type=Path)
    args = parser.parse_args()
    lines = args.fifo_log.read_text().splitlines()
    events = {}
    for line in lines:
        if line.startswith('{"event":'):
            e = json.loads(line)
            events[e["event"]] = e
    status = events.get("task_exit")
    released = events.get("lease_released")
    lease = events.get("lease_acquired")
    completed = (status is not None and status["code"] == 0 and not status["tainted"]
                 and not status["timed_out"] and lease is not None and released is not None
                 and lease["ticket"] == released["ticket"] and "RNA_SYSTEM_COMPLETE" in lines)
    a0 = json.loads((HERE / "result/summary.json").read_text())["records"]
    steps = read_rows(lines, "RNA_SYSTEM_STEP")
    probes = read_rows(lines, "RNA_PROJECTION_WITNESS")
    diff = read_rows(lines, "RNA_SYSTEM_COMPARE")
    if completed:
        assert [(r["arm"], r["update"]) for r in steps] == [(arm, i) for arm in ARMS for i in (1, 2)]
        assert {r["reference"] for r in diff} == set(ARMS[:2]) and len(probes) == 1
    print(json.dumps(dict(completed=completed, lease=lease, exit=status, release=released,
         controlled=panel(a0, probes[0]) if probes else None, real_first_endpoints=real_endpoints(a0, steps),
         steps=steps, full_same_device_tensor_differences=diff, stdout_tail=lines[-20:] if not completed else None),
         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
