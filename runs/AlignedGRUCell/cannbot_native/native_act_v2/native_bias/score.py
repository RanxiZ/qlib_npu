"""Summarize a clean, guarded bias and two-step device job."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from compare_a100 import NAMES, compare


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def main():
    bias_log = Path(sys.argv[1])
    steps_inputs = records(Path(sys.argv[2]))
    inputs = records(bias_log)
    events = {row["event"]: row for row in inputs if "event" in row}
    assert "GRU_NATIVE_BIAS_END B800_PASS" in bias_log.read_text().splitlines()
    assert not events["task_exit"]["timed_out"] and not events["task_exit"]["tainted"]
    ticket = events["lease_acquired"]["ticket"]
    assert ticket == events["lease_released"]["ticket"]
    ref = {row["rows"]: row for row in records(HERE.parents[2] / "a100_native_receipt.log")}
    shapes = {}
    for row in (x for x in inputs if "rows" in x):
        n = row["rows"]
        assert row["inputs"] == ref[n]["inputs"] and len(row["outputs"]) == len(NAMES)
        a100 = {k: compare(a, b) for k, a, b in zip(NAMES, row["outputs"], ref[n]["outputs"])}
        assert row["same"] == [x["full_sha_match"] for x in a100.values()]
        shapes[n] = {"a100": a100, "backward_us": row["backward_us"]}
    assert set(shapes) == {800, 16000, 5207}
    step_events = {row["event"]: row for row in steps_inputs if "event" in row}
    assert step_events["task_exit"]["code"] == 0 and not step_events["task_exit"]["timed_out"] and not step_events["task_exit"]["tainted"]
    step_ticket = step_events["lease_acquired"]["ticket"]
    assert step_ticket == step_events["lease_released"]["ticket"]
    updates = [row for row in steps_inputs if "step" in row]
    assert [row["step"] for row in updates] == [1, 2]
    assert all(row["rng_equal"] for row in updates)
    for row in updates:
        assert set(row["adam_step"].values()) == {row["step"]}
        assert len(row["tensors"]) == 5 * len(row["adam_step"]) + 3
    print(json.dumps({"bias_ticket": ticket,
                      "bias_outer_exit_code": events["task_exit"]["code"],
                      "bias_queue_wait_seconds": events["lease_acquired"]["queue_wait_seconds"],
                      "bias_task_seconds": events["task_exit"]["task_seconds"], "shapes": shapes,
                      "steps_ticket": step_ticket,
                      "steps_queue_wait_seconds": step_events["lease_acquired"]["queue_wait_seconds"],
                      "steps_task_seconds": step_events["task_exit"]["task_seconds"], "updates": updates},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
