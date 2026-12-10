"""Validate a finished FIFO receipt and compare its compact witnesses with A100."""
import argparse
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent), str(here.parents[2])]
from compare_a100 import compare
from tanh_regression import as_float, metrics, score


OUTPUTS = ("y", "di", "dg", "dh", "dbi", "dbg")


def parse_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("receipt", type=Path)
    args = cli.parse_args()
    rows = parse_rows(args.receipt)
    events = {row["event"]: row for row in rows if "event" in row}
    finished = events["task_exit"]
    assert finished["code"] == 0 and not finished["tainted"] and not finished["timed_out"]
    ticket = events["lease_acquired"]["ticket"]
    assert ticket == events["lease_released"]["ticket"]
    assert "GRU_FULL_TANH_NPU_END" in args.receipt.read_text().splitlines()
    primitives = {row["primitive"]: row for row in rows if "primitive" in row}
    assert set(primitives) == {"EX2", "RCP"} and all(
        row["different"] == 0 and row["count"] == 1 << 23 for row in primitives.values())
    refs = {row["rows"]: row for row in parse_rows(here.parents[2] / "a100_native_receipt.log")}
    previous = {row["rows"]: row for row in parse_rows(here.parents[2] / "a100_comparison.jsonl")}
    results = {"fifo_ticket": ticket, "queue_wait_seconds": events["lease_acquired"]["queue_wait_seconds"],
               "task_seconds": finished["task_seconds"], "shapes": {}}
    results["primitive_checks"] = primitives
    cases = [row for split in ("fit", "holdout")
             for row in json.loads((here.parent / f"tanh_{split}.json").read_text())]
    for row in (item for item in rows if "rows" in item):
        n = row["rows"]
        ref = refs[n]
        assert row["inputs"] == ref["inputs"] and ref["evidence"] == "PyTorch CUDA fused cell"
        frozen = [ref["outputs"][0], *ref["outputs"][2:]]
        paths = {}
        for tag, observed in row["paths"].items():
            assert len(observed["outputs"]) == len(frozen) == len(OUTPUTS)
            paths[tag] = {k: observed[k] for k in ("fwd_us", "fwd_bwd_us", "saved")}
            paths[tag]["a100"] = {k: compare(a, b) for k, a, b in zip(OUTPUTS, observed["outputs"], frozen)}
        paths["mature_archived_a100"] = previous[n]["mature"]
        results["shapes"][n] = paths
        if n == 800:
            coords = {item["coordinate"] for item in cases}
            witnesses = [item for item in row["fixed_arguments"] if item["coordinate"] in coords]
            results["fixed_tanh"] = score(cases, witnesses)
            fixed_before = {item["coordinate"]: item["old_bits"] for item in witnesses}
            for split, group in results["fixed_tanh"].items():
                selected = [item for item in cases if item["split"] == split]
                group["rerun_old_npu"] = metrics([(fixed_before[item["coordinate"]], item["a100_bits"])
                                                  for item in selected])
                small_before = {item["coordinate"]: item["small_bits"] for item in witnesses}
                group["rerun_small_tanh"] = metrics([(small_before[item["coordinate"]], item["a100_bits"])
                                                      for item in selected])
                group["small_branch_matches"] = sum(
                    item["output_bits"] == next(case["a100_bits"] for case in selected
                                                if case["coordinate"] == item["coordinate"])
                    for item in witnesses if abs(as_float(item["input_bits"])) < as_float(0x3f19999a)
                    and any(case["coordinate"] == item["coordinate"] for case in selected)
                )
    assert set(results["shapes"]) == {800, 16000, 5207}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
