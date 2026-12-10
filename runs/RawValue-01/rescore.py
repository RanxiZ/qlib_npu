"""Re-read preserved GRU archives, without running a model or rewriting its data."""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
sys.path.insert(0, str(ROOT / "tools"))
from raw_compare import compare, load


def rounded_mse(pairs, digits):
    return {f"{epoch}/{split}": {"value": v, "precision": "rounded", "digits": digits}
            for epoch, pair in enumerate(pairs)
            for split, v in zip(("train_eval", "valid"), pair)}


def result():
    a0 = load(RUNS / "NativeQualification/reference.json")
    a0_log = load(RUNS / "Trajectory-01/a0_receipt.json")
    assert a0["recorder"] == a0_log["recorder"] and len(a0_log["mse_pairs"]) == a0["epochs"]
    a0["mse"] = rounded_mse(a0_log["mse_pairs"], a0_log["logged_decimals"])

    gs = load(RUNS / "GSPEC-16/result.json")
    gs_bytes = (RUNS / "GSPEC-16/formal.log").read_bytes()
    assert hashlib.sha256(gs_bytes).hexdigest() == "faac0799f7590ca5665524385479546e07bacc583072249476832a51cdf51bf5"
    assert gs["recorder"] == "de447b0b0e1f415989dd434e26eaaba1"
    gs_log = gs_bytes.decode()
    pairs = re.findall(r"\btrain -([\d.]+), valid -([\d.]+)", gs_log)
    best = re.findall(r"best score: .* @ (\d+)", gs_log)
    assert all(len(v.split(".")[1]) == 6 for pair in pairs for v in pair)
    assert len(pairs) == 15 and len(best) == 1
    gs.update(mse=rounded_mse(pairs, 6), epochs=len(pairs), best_epoch=int(best[0]))

    native = RUNS / "AlignedGRUCell/cannbot_native/native_act_v2"
    v2_dir = native / "native_bias"
    v2_summary = load(v2_dir / "first_qrun_result.json")
    v2 = load(v2_dir / "first_qrun_artifacts.json")
    v2_log = (v2_dir / "first_qrun.log").read_text()
    assert v2["recorder"] == v2_summary["recorder"]["recorder"] and v2["recorder"] in v2_log
    v2_mse = {}
    for line in v2_log.splitlines():
        if line.startswith("NATIVE_ACT "):
            row = json.loads(line.removeprefix("NATIVE_ACT "), parse_float=str)
            if row["event"] == "mse":
                k = f'{row["epoch"]}/{row["split"]}'
                assert k not in v2_mse
                v2_mse[k] = row["mse"]
    assert len(v2_mse) == 2 * v2_summary["epochs"]
    v2.update(mse=v2_mse, epochs=v2_summary["epochs"], best_epoch=v2_summary["best_epoch"])
    for run in (gs, v2):
        run["metrics"] = {name: run["metrics"][name] for name in a0["metrics"]}

    controlled = native / "controlled_sequence"
    ref = load(controlled / "witness.json")
    log = (controlled / "npu_preflight.log").read_text()
    policies = {}
    for line in log.splitlines():
        if line.startswith("RESULT midpoint "):
            row = json.loads(line.removeprefix("RESULT midpoint "), parse_float=str)
            policies[row["policy"]] = row["output"]
    assert set(policies) == {"FP32", "HF32"} and '"tainted": false' in log and '"lease_released"' in log
    def sample(panel):
        return {"operator_panels": {"L1 recurrent controlled output/30 coordinates":
                                   [item for row in panel for item in row]}}

    old_index = load(RUNS / "Truncation-01/scores.json")
    assert old_index["reference"] == a0["recorder"]
    historical = {}
    for rid, entry in old_index["complete_runs"].items():
        # The original archived value field only. Prefix scores and old error fields are ignored.
        m = {name: rec["value"] for name, rec in entry["metrics"].items()}
        assert set(m) == set(a0["metrics"])
        historical[rid] = {"archive": entry["source"],
                           "metrics": compare({"metrics": a0["metrics"]}, {"metrics": m})["metrics"]}

    return {"GSPEC-16": compare(a0, gs),
            "NativeAct-V2-TrainOnly": compare(a0, v2, gs),
            "L1-recurrent-controlled": compare(sample(ref), sample(policies["FP32"]), sample(policies["HF32"])),
            "historical_complete_run_metrics": historical}


if __name__ == "__main__":
    (HERE / "result.json").write_text(json.dumps(result(), ensure_ascii=False, indent=2) + "\n")
