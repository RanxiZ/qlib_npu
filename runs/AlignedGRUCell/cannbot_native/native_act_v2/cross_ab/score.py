"""Compute archived/new factorial contrasts with the official prefix scorer."""
from decimal import Decimal
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
RUNS = next(parent for parent in HERE.parents if parent.name == "runs")


def read(path):
    return json.loads(path.read_text())


def main():
    score = runpy.run_path(str(RUNS / "Truncation-01/score.py"))["score_metrics"]
    ref = read(RUNS / "NativeQualification/reference.json")
    old = {
        "A": read(RUNS / "GSPEC-16/result.json")["metrics"],
        "B": read(HERE.parent / "native_bias/first_qrun_artifacts.json")["metrics"],
    }
    log = (HERE / "receipt.log").read_text()
    tags = {name: [] for name in ("ARM", "BACKTEST", "SAME_INFERENCE_WEIGHT_DELTA",
                                 "ORIGINAL_INFERENCE_WEIGHT_DELTA", "PREDICTION_INTERACTION")}
    for line in log.splitlines():
        tag, _, payload = line.partition(" ")
        if tag in tags:
            tags[tag].append(json.loads(payload))
    arms = {row["arm"]: row for row in tags["ARM"]}
    business = {row["arm"]: row for row in tags["BACKTEST"]}
    assert len(tags["ARM"]) == len(tags["BACKTEST"]) == 2 and arms.keys() == business.keys() == {"A", "B"}
    scores = {f"{arm}_old": score(values, ref["metrics"]) for arm, values in old.items()}
    new = {}
    for arm, row in arms.items():
        bt = business[arm]
        metrics = old[arm] if bt["reused"] else bt["metrics"]
        new[arm] = {**metrics, **row["metrics"]}
        scores[arm] = score(new[arm], ref["metrics"])
        assert scores[arm]["unknown"]["all"] == [0] * 5
    contrasts = {}
    for k in ref["metrics"]:
        a0, b0, a, b = (Decimal(m[k]) for m in (old["A"], old["B"], new["A"], new["B"]))
        contrasts[k] = {name: str(v) for name, v in {
            "inference_on_gspec16": a - a0, "inference_on_v2": b - b0,
            "weight_under_original": b0 - a0, "weight_under_v2": b - a,
            "interaction": (b - b0) - (a - a0),
        }.items()}
    changes = {}
    for arm in arms:
        changes[arm] = {}
        for digit in map(str, range(4, 9)):
            def passed(name):
                return {k for k, row in scores[name]["metrics"].items() if row["checks"][digit]["pass"]}
            prior, now = passed(f"{arm}_old"), passed(arm)
            changes[arm][digit] = {"new": sorted(now - prior), "lost": sorted(prior - now)}
    result = dict(reference=ref["recorder"], scores=scores, contrasts=contrasts,
                  changes=changes, observed=tags)
    (HERE / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for name, values in scores.items():
        print(name, values["counts"], values["failed4"])


if __name__ == "__main__":
    main()
