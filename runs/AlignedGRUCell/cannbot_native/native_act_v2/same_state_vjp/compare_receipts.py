"""Compare independent CUDA/NPU fixed-state VJP witnesses without full tensor exchange."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tanh_regression import metrics
from witness import NAMES


def load(path, backend):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    [witness] = [row for row in rows if row.get("backend") == backend]
    return witness


def compare_pair(a100, npu, frozen):
    if a100["inputs"] != frozen or npu["inputs"] != frozen:
        raise ValueError("fixed saved-state or upstream gradient identity failed")
    if not any("gru_cell_backward<float, float, int, 1>" in name
               for name in a100["dispatch"]["kernels"]):
        raise ValueError("A100 backward identity unverified")
    result = {}
    for name in NAMES:
        reference, actual = a100["outputs"][name], npu["outputs"][name]
        if reference["shape"] != actual["shape"] or reference["positions"] != actual["positions"]:
            raise ValueError(f"{name}: output positions misaligned")
        exact = reference["sha"] == actual["sha"]
        errors = metrics(list(zip(actual["fp32_bits"], reference["fp32_bits"])))
        if exact and errors["bit_matches"] != errors["count"]:
            raise ValueError(f"{name}: samples disagree with full output hash")
        result[name] = {"full_sha_match": exact, "full_error": "EXACT_ZERO" if exact else "UNKNOWN",
                        "sample": errors, "a100_sha": reference["sha"], "npu_sha": actual["sha"]}
    for d, bias in (("di", "dbi"), ("dg", "dbg")):
        same = result[d]["full_sha_match"]
        result[bias]["reduction_input_identical"] = same
        result[bias]["isolated_reduction_difference"] = not result[bias]["full_sha_match"] if same else None
    return result


if __name__ == "__main__":
    a100, npu = (load(Path(path), backend) for path, backend in zip(sys.argv[1:], ("cuda", "npu")))
    identity = json.loads((HERE / "input_identity.json").read_text())
    print(json.dumps(compare_pair(a100, npu, identity), indent=2, allow_nan=False))
