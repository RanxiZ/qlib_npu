"""Report raw values for the four requested arms from one new inference run."""
from decimal import Decimal, ROUND_DOWN
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RUNS = next(p for p in HERE.parents if p.name == "runs")
sys.path.insert(0, str(RUNS.parent / "tools"))
from raw_compare import compare, load


def stage_mse(qrun, a0_trajectory):
    """Classify the stage only where the whole displayed interval supports it."""
    records = {}
    digits = a0_trajectory["logged_decimals"]
    radius = Decimal(5).scaleb(-digits-1)
    unit = Decimal("0.0001")
    for key, row in qrun["mse"].items():
        a, b = row["a100"], row["npu"]
        assert a["precision"] == "rounded" and a["digits"] == digits and b["precision"] == "raw"
        midpoint, actual = Decimal(a["value"]), Decimal(b["value"])
        lo, hi = midpoint-radius, midpoint+radius
        target = actual.quantize(unit, rounding=ROUND_DOWN)
        prefixes = [x.quantize(unit, rounding=ROUND_DOWN) for x in (lo, hi)]
        stage = "PASS" if prefixes == [target, target] else (
            "FAIL" if not prefixes[0] <= target <= prefixes[1] else "UNKNOWN")
        records[key] = dict(a100_display=a["value"], a100_possible_closed_interval=[str(lo),str(hi)],
                            candidate_raw=b["value"], exact_error=None, stage_four_digits=stage)
    return records


def main():
    log = (HERE / "fixed_inference.log").read_bytes()
    text = log.decode()
    records, results = {}, {}
    for line in text.splitlines():
        if line.startswith('{"event":'):
            row = json.loads(line)
            records[row["event"]] = row
        elif line.startswith("RESULT "):
            _, name, data = line.split(" ", 2)
            results[name] = json.loads(data, parse_float=str)
    assert records["task_exit"]["code"] == 0 and not records["task_exit"]["tainted"]
    ticket = records["lease_released"]["ticket"]
    assert ticket == records["enqueued"]["ticket"]
    [remote] = re.findall(r"GRU_L1_FIXED_LOCAL (/workspace/gru_alignment/l1_recurrent_fp32_fixed\.\w+)", text)
    a0 = load(RUNS/"NativeQualification/reference.json")
    gs = load(RUNS/"GSPEC-16/result.json")
    qrun = load(HERE/"qrun_result.json")
    c = qrun["archive"]
    d = {"metrics":results["business"]["metrics"], "recorder":c["recorder"]}
    assert results["prediction"]["recorder"] == c["recorder"]
    assert results["prediction"]["named_sha"] == qrun["stages"]["checkpoint"]["named_sha256"]
    for item in (gs,c,d):
        item["metrics"] = {k:item["metrics"][k] for k in a0["metrics"]}
    report = {
        "ticket":ticket, "receipt_sha256":hashlib.sha256(log).hexdigest(), "remote":remote,
        "workflow":records["task_exit"], "queue_wait_seconds":records["lease_acquired"]["queue_wait_seconds"],
        "prediction":results["prediction"], "business":results["business"],
        "A_against_B":compare(a0,gs)["metrics"], "A_against_C":compare(a0,c)["metrics"],
        "A_against_D":compare(a0,d,c)["metrics"],
        "same_weight_D_minus_C":compare(c,d)["metrics"],
        "fifo95_mse_stage":stage_mse(qrun,load(RUNS/"Trajectory-01/a0_receipt.json")),
    }
    (HERE/"fixed_inference_result.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
