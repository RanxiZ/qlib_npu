"""Compare archived unrounded ALSTM values. No thresholds, training or replay."""
import argparse
import json
import sys
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT.parent / "_handoff"))
from decimal_agreement import matching_decimal_places

HISTORY = ROOT / "runs/Truncation-review/scores.json"
NATIVE = ROOT / "runs/Compatibility-system/revision/NativeAct-V2/qrun/scores.json"


def read(path):
    return json.loads(path.read_text(), parse_float=Decimal)


def finite(value):
    if value is None:
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def compare(reference, candidate):
    a, b = finite(reference), finite(candidate)
    result = dict(a100=None if a is None else str(a), npu=None if b is None else str(b),
                  signed=None, absolute=None, relative=None, matching_decimal_places=None)
    if a is None or b is None:
        return dict(result, status="UNKNOWN_MISSING_OR_NONFINITE")
    with localcontext() as ctx:
        ctx.prec = max(50, max(a.adjusted(), b.adjusted()) - min(a.as_tuple().exponent, b.as_tuple().exponent) + 4)
        error = b - a
        relative = str(abs(error / a)) if a else "0" if not error else None
        return dict(result, status="RAW", signed=str(error), absolute=str(abs(error)), relative=relative,
                    matching_decimal_places=matching_decimal_places(a, b))


def compare_mse(epoch, split, raw_reference=None, raw_candidate=None,
                recorded_reference=None, recorded_candidate=None):
    result = compare(raw_reference, raw_candidate)
    if result["status"] != "RAW" and (recorded_reference is not None or recorded_candidate is not None):
        result["status"] = "UNKNOWN_ROUNDED_LOG"
    return dict(result, epoch=epoch, split=split, a100_log=recorded_reference, npu_log=recorded_candidate)


def historical_trajectory(record):
    return [
        compare_mse(row["epoch"], split, recorded_reference=row["reference_log"],
                    recorded_candidate=row["candidate_log"])
        for split, logs in record.get("mse", {}).items() for row in logs.get("rows", [])
    ]


def build(historical, native):
    a0 = historical["reference_log"]
    records = [*historical["runs"], dict(
        name="NativeAct-V2", id=native["recorder"], metrics=native["metrics"],
        scope="independent_complete_seed20261123", epochs=native["epochs"],
        best_epoch=native["best_epoch"], seconds=native["qrun_seconds"],
        source=str(NATIVE.relative_to(ROOT)),
    )]
    base_by_metric = {k: compare(m.get("reference"), m.get("raw"))
                      for r in records if r["name"] == "MSPEC-07" for k, m in r["metrics"].items()}
    result = []
    for record in records:
        metrics = {}
        for name, value in record["metrics"].items():
            comparison = compare(value.get("reference"), value.get("raw"))
            before = base_by_metric.get(name, {}).get("absolute")
            after = comparison["absolute"]
            comparison["mspec07_absolute"] = before
            comparison["absolute_change_vs_mspec07"] = (
                compare(before, after)["signed"] if before is not None and after is not None else None
            )
            metrics[name] = comparison
        trajectory = historical_trajectory(record)
        if record["id"] == native["recorder"]:
            trajectory = [compare_mse(t["epoch"], t["split"], raw_candidate=t["mse"],
                                      recorded_reference=t.get("a0_rounded")) for t in native["trajectory"]]
        result.append(dict(name=record["name"], id=record["id"], scope=record["scope"],
                           source=record.get("source"), seconds=record.get("seconds"),
                           natural_epochs=dict(a100=a0["epochs"], npu=record.get("epochs")),
                           natural_best_epoch=dict(a100=a0["best_epoch"], npu=record.get("best_epoch")),
                           trajectory=trajectory, metrics=metrics))
    return dict(reference_id=historical["reference_id"], runs=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new report path. Defaults to stdout.")
    args = parser.parse_args()
    report = json.dumps(build(read(HISTORY), read(NATIVE)), ensure_ascii=False, indent=2, default=str) + "\n"
    if args.output:
        with args.output.open("x") as handle:
            handle.write(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
