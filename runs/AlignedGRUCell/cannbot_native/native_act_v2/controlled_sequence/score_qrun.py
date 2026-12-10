"""Score the completed FIFO run from original values, preserving rounded-log gaps."""
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RUNS = next(p for p in HERE.parents if p.name == "runs")
sys.path.insert(0, str(RUNS.parent / "tools"))
from raw_compare import compare, load


def rounded(pairs):
    return {f"{epoch}/{name}": {"value": value, "precision": "rounded", "digits": 6}
            for epoch, pair in enumerate(pairs)
            for name, value in zip(("train_eval", "valid"), pair)}


def main():
    log = (HERE / "qrun.log").read_bytes()
    text = log.decode()
    events, stages, mse = {}, {}, {}
    summary = None
    [local] = re.findall(r"GRU_L1_QRUN_LOCAL (/workspace/gru_alignment/l1_recurrent_fp32_qrun\.\w+)", text)
    for line in text.splitlines():
        if line.startswith('{"event":'):
            entry = json.loads(line)
            events[entry["event"]] = entry
        elif line.startswith("L1_FP32_ARTIFACTS "):
            assert summary is None
            summary = json.loads(line.removeprefix("L1_FP32_ARTIFACTS "), parse_float=str)
        elif line.startswith("L1_FP32 "):
            row = json.loads(line.removeprefix("L1_FP32 "), parse_float=str)
            kind = row["event"]
            if kind == "mse":
                key = f'{row["epoch"]}/{row["split"]}'
                assert key not in mse and not row["mse"].startswith("-")
                mse[key] = row["mse"]
            else:
                stages[row.get("name", kind)] = row
    assert summary and summary["remote"] == local
    assert summary["prediction_rows"] == 261207 and summary["backtest_days"] == 871
    assert events["task_exit"]["code"] == 0 and not events["task_exit"]["tainted"]
    assert events["lease_released"]["ticket"] == events["enqueued"]["ticket"]
    assert "FIRST_UPDATE_IDENTITY_PASS" in text and "FIRST_ADAM_PASS" in text
    assert stages["complete"]["train_layer_calls"]["64"] > 0
    assert stages["complete"]["train_layer_calls"]["20"] == stages["complete"]["train_layer_calls"]["64"]
    [best] = re.findall(r"best score: .* @ (\d+)", text)
    [wall] = re.findall(r"(?m)^COMPLETE (\d+(?:\.\d+)?)", text)
    epochs = stages["complete"]["eval_calls"] // 2
    assert set(mse) == {f"{i}/{s}" for i in range(epochs) for s in ("valid", "train_eval")}
    a0 = load(RUNS / "NativeQualification/reference.json")
    a0_log = load(RUNS / "Trajectory-01/a0_receipt.json")
    assert a0["recorder"] == a0_log["recorder"] and a0_log["logged_decimals"] == 6
    a0["mse"] = rounded(a0_log["mse_pairs"])
    baseline = load(RUNS / "GSPEC-16/result.json")
    parent = (RUNS / "GSPEC-16/formal.log").read_text()
    rounded_lines = re.findall(r"\btrain -([\d.]+), valid -([\d.]+)", parent)
    [parent_best] = re.findall(r"best score: .* @ (\d+)", parent)
    [parent_wall] = re.findall(r"(?m)^COMPLETE (\d+(?:\.\d+)?)", parent)
    assert all(len(v.split(".")[1]) == 6 for pair in rounded_lines for v in pair)
    baseline.update(epochs=len(rounded_lines), best_epoch=int(parent_best), mse=rounded(rounded_lines))
    candidate = {**summary, "epochs": epochs, "best_epoch": int(best), "mse": mse}
    for run in (baseline, candidate):
        run["metrics"] = {key: run["metrics"][key] for key in a0["metrics"]}
    result = compare(a0, candidate, baseline)
    result.update(ticket=events["lease_released"]["ticket"], archive=summary, stages=stages,
                  queue_wait_seconds=events["lease_acquired"]["queue_wait_seconds"],
                  task_seconds=events["task_exit"]["task_seconds"], candidate_seconds=wall,
                  baseline_seconds=parent_wall, a100_seconds=str(a0["seconds"]),
                  baseline_natural_fit=compare(a0, baseline)["natural_fit"],
                  log_sha256=hashlib.sha256(log).hexdigest())
    (HERE / "qrun_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("scores_ready", epochs, best, wall)


if __name__ == "__main__":
    main()
