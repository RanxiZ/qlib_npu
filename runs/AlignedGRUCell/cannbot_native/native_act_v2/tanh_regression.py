"""Freeze matched-input witnesses and score raw FP32 device outputs by split."""
import argparse
import json
import math
from pathlib import Path
import struct


def as_float(bits):
    return struct.unpack("<f", struct.pack("<i", bits))[0]


def cases_from_comparison(path):
    records = json.loads(path.read_text())["coordinate_results"]
    return [
        {
            "coordinate": int(coord),
            "split": row["split"],
            "input_bits": row["matched_tanh_input_fp32_bits"],
            "a100_bits": row["cuda_n_fp32_bits"],
            "old_npu_bits": row["npu_n_fp32_bits"],
        }
        for coord, row in records.items()
        if row["same_saved_reset_and_fma_tanh_input"]
    ]


def metrics(pairs):
    errors = [abs(as_float(actual) - as_float(ref)) for actual, ref in pairs]
    if not all(math.isfinite(error) for error in errors):
        raise ValueError("nonfinite device result")
    return {
        "count": len(pairs),
        "bit_matches": sum(actual == ref for actual, ref in pairs),
        "mae": math.fsum(errors) / len(errors),
        "rms": math.sqrt(math.fsum(error**2 for error in errors) / len(errors)),
        "p99": sorted(errors)[math.ceil(0.99 * len(errors)) - 1],
        "max_abs": max(errors),
    }


def score(cases, outputs):
    key = lambda row: (row["coordinate"], row["input_bits"])
    expected = {key(row) for row in cases}
    candidate = {key(row): row["output_bits"] for row in outputs}
    if expected != candidate.keys() or len(outputs) != len(expected):
        raise ValueError("device receipt coordinates or input bits differ from the frozen witnesses")
    results = {}
    for split in ("fit", "holdout"):
        rows = [row for row in cases if row["split"] == split]
        results[split] = {
            "old_npu": metrics([(row["old_npu_bits"], row["a100_bits"]) for row in rows]),
            "candidate": metrics([(candidate[key(row)], row["a100_bits"]) for row in rows]),
        }
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("comparison", type=Path)
    cli.add_argument("--device-output", type=Path, help="JSON list of coordinate, input_bits and output_bits")
    args = cli.parse_args()
    cases = cases_from_comparison(args.comparison)
    if args.device_output is None:
        result = cases
    else:
        result = score(cases, json.loads(args.device_output.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
