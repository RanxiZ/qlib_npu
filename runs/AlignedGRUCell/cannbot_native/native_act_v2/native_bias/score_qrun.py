"""Score the one completed qrun against the immutable A100 and GSPEC-16 records."""
import json
from pathlib import Path
import re
import sys
from datetime import datetime
from decimal import Decimal

here = Path(__file__).resolve().parent
runs = next(p for p in here.parents if p.name == "runs")
sys.path.insert(0, str(runs / "Truncation-01"))
from score import aligned, score_metrics


def load(path):
    return json.loads(path.read_text())


def conservative(a0, candidate):
    a0, candidate = Decimal(a0), Decimal(str(candidate))
    half = Decimal("0.0000005")
    outcomes = [aligned(x, candidate, 4) for x in (a0 - half, a0 + half)]
    if all(outcomes):
        return "PASS"
    if not any(outcomes) and not (a0 - half <= candidate <= a0 + half):
        from score import target
        interval = target(candidate, 4)
        if a0 + half < Decimal(interval["low"]) or a0 - half > Decimal(interval["high"]):
            return "FAIL"
    return "UNKNOWN"


def main():
    log = Path(sys.argv[1]).read_text()
    actual = load(Path(sys.argv[2]))
    ref = load(runs / "NativeQualification/reference.json")
    baseline = load(runs / "GSPEC-16/result.json")
    historical = load(runs / "Trajectory-01/a0_receipt.json")
    base_trajectory = re.findall(r"train -([\d.]+), valid -([\d.]+)",
                                 (runs / "GSPEC-16/formal.log").read_text())
    assert "FIRST_UPDATE_IDENTITY_PASS" in log and "FIRST_ADAM_PASS" in log
    events = {r["event"]: r for line in log.splitlines() if line.startswith('{"event":')
              for r in (json.loads(line),)}
    final = events["task_exit"]
    assert final["code"] == 0 and not final["timed_out"] and not final["tainted"]
    assert events["lease_acquired"]["ticket"] == events["lease_released"]["ticket"]
    records = [json.loads(line.removeprefix("NATIVE_ACT ")) for line in log.splitlines()
               if line.startswith("NATIVE_ACT ")]
    evals = {}
    for row in (r for r in records if r["event"] == "mse"):
        evals.setdefault(row["epoch"], {})[row["split"]] = row["mse"]
    best = int(re.findall(r"best score: .* @ (\d+)", log)[-1])
    for i, row in evals.items():
        for col, split in enumerate(("train_eval", "valid")):
            if i < len(historical["mse_pairs"]):
                row[split + "_a100_logged"] = historical["mse_pairs"][i][col]
                row[split + "_a100_4"] = conservative(row[split + "_a100_logged"], row[split])
            if i < len(base_trajectory):
                row[split + "_gspec16_logged"] = base_trajectory[i][col]
    a = score_metrics(actual["metrics"], ref["metrics"])
    b = score_metrics(baseline["metrics"], ref["metrics"])
    phase1 = {
        split: len(evals) == 15 and all(r.get(split + "_a100_4") == "PASS" for r in evals.values())
        for split in ("train_eval", "valid")
    }
    phase1.update(total_epochs=len(evals) == 15, best_epoch=best == 4)
    phase1.update({name: a["metrics"][name]["checks"]["4"]["pass"]
                   for name in ("IC", "ICIR", "Rank IC", "Rank ICIR")})
    elapsed = float(re.findall(r"^COMPLETE ([\d.]+)", log, flags=re.M)[-1])
    stage = {r["name"]: r["seconds"] for r in records if r["event"] == "stage"}
    cell_cost, = [r for r in records if r["event"] == "cell_cost"]
    begins = re.findall(r"\(([^)]+)\) INFO - qlib.GRU_NPU - \[GRU_NPU.py:\d+\] - Epoch\d+:", log)
    ends = re.findall(r"\(([^)]+)\) INFO - qlib.GRU_NPU - \[GRU_NPU.py:\d+\] - evaluating\.\.\.", log)
    def ts(s):
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f")
    if len(begins) == len(ends) == len(evals):
        stage["epoch_train_log_seconds"] = [(ts(y) - ts(x)).total_seconds() for x, y in zip(begins, ends)]
    stage["train_eval"] = cell_cost["train_eval_ns"] / 1e9
    stage["valid"] = cell_cost["valid_ns"] / 1e9
    report = dict(recorder=actual, reference=ref["recorder"], baseline=baseline["recorder"],
                  counts=a["counts"], baseline_counts=b["counts"], metric_details=a["metrics"],
                  baseline_details=b["metrics"], epochs=len(evals), best_epoch=best, trajectory=evals,
                  phase1=phase1, phase1_passed=sum(x is True for x in phase1.values()),
                  telemetry=records, stages_seconds=stage, cell_cost=cell_cost,
                  process_seconds=final["task_seconds"], qrun_seconds=elapsed,
                  speedup=ref["seconds"]/final["task_seconds"],
                  internal_timer_speedup=ref["seconds"]/elapsed,
                  queue_wait_seconds=events["lease_acquired"]["queue_wait_seconds"])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
