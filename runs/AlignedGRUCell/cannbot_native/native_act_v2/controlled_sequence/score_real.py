"""Archive actual full NPU pair statistics and sparse A100 numeric pairs."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNS = next(p for p in HERE.parents if p.name == "runs")
sys.path.insert(0, str(RUNS.parent / "tools"))
from raw_compare import compare


def main():
    log = (HERE / "real_sequence.log").read_bytes()
    rows = {"A": {}, "B": {}, "C": {}}
    pairs, updates, update_pairs = [], [], []
    identity, coordinates, whole_hashes = {}, {}, {}
    exit_record = release = complete = None
    for line in log.decode().splitlines():
        if line.startswith("{"):
            event = json.loads(line)
            if event.get("event") == "task_exit":
                exit_record = event
            elif event.get("event") == "lease_released":
                release = event
        if not line.startswith("RESULT "):
            continue
        _, tag, data = line.split(" ", 2)
        row = json.loads(data, parse_float=str)
        if tag == "fixed_vjp":
            k, arm = row["name"], row["arm"]
            whole_hashes.setdefault(arm, {})[k] = {x: row[x] for x in ("sha", "shape")}
            if "a100" in row:
                assert k not in identity or identity[k] == row["a100"]
                identity[k], coordinates[k], rows[arm][k] = row["a100"], row["indices"], row["npu"]
        elif tag == "fixed_vjp_pair":
            pairs.append(row)
        elif tag == "step":
            updates.append(row)
        elif tag == "step_pair":
            update_pairs.append(row)
        elif tag == "complete":
            complete = row
    assert complete == {"updates_per_arm": 2}
    assert release and exit_record and not exit_record["tainted"] and exit_record["code"] == 0
    assert len(updates) == 6 and len(identity) == 11
    point_panels = {arm: compare({"operator_panels": identity}, {"operator_panels": rows[arm]},
                                 {"operator_panels": rows["A"]})["operator_panels"] for arm in "ABC"}
    summary = {"ticket": release["ticket"], "receipt_sha256": hashlib.sha256(log).hexdigest(),
               "a100_coordinates": coordinates, "point_panels": point_panels, "whole_npu_hashes": whole_hashes,
               "whole_npu_pairs": pairs, "real_updates": updates, "real_update_pairs": update_pairs,
               "a100_projection_full_operands": "UNKNOWN", "a100_full_sequence_cross_device_error": "UNKNOWN"}
    (HERE / "real_sequence_result.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
