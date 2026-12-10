"""Score A100 receipt samples and exact full-output hashes after operand validation."""
import json
from math import isfinite, sqrt
from pathlib import Path
import sys

NAMES = ("y", "workspace", "di", "dg", "dh", "dbi", "dbg")


def compare(pred, ref):
    left, right = pred["points"], ref["points"]
    assert len(left) == len(right) == 32 and all(map(isfinite, left+right))
    delta = sorted(abs(x-y) for x,y in zip(left,right))
    equal = pred["sha"] == ref["sha"]
    assert not equal or delta[-1] == 0
    rms = sqrt(sum(d*d for d in delta)/32)
    reference_rms = sqrt(sum(v*v for v in right)/32)
    return dict(candidate_sha=pred["sha"], a100_sha=ref["sha"], full_sha_match=equal,
                full_metrics="EXACT_ZERO" if equal else "UNKNOWN",
                sample_count=32, sample_max=delta[-1], sample_mae=sum(delta)/32,
                sample_rms=rms, sample_relative_rms=rms/reference_rms if reference_rms else None,
                sample_p99=delta[-2]+.69*(delta[-1]-delta[-2]))


def compare_receipts(a100, local):
    assert a100[0] == "ALIGNED_GRU_A100_BEGIN" and a100[-1] == "ALIGNED_GRU_A100_END"
    assert "EXIT_STATUS=0" in local
    refs = [json.loads(line) for line in a100[1:-1]]
    a100_rows = {row["rows"]:row for row in refs}
    assert len(a100_rows) == len(refs)
    for line in local:
        if not line.startswith("RESULT "):
            continue
        row = json.loads(line[7:])
        if row["case"] != "portable":
            continue
        ref = a100_rows.get(row["rows"])
        if (ref is None or ref.get("inputs") != row["inputs"] or
                ref.get("evidence") != "PyTorch CUDA fused cell" or "A100" not in ref.get("device", "")):
            yield dict(rows=row["rows"], status="UNKNOWN", reason="missing receipt or unverified input / upstream / device identity")
            continue
        kernels = ref.get("kernels", [])
        if not all(any(key in name for name in kernels) for key in ("gru_cell_forward","gru_cell_backward")):
            yield dict(rows=row["rows"], status="UNKNOWN", reason="fused CUDA forward/backward kernel identity not verified",
                       kernels=kernels)
            continue
        z = row["portable_points"]
        assert len(z["aligned"]) == len(ref["outputs"]) == 7 and len(z["native"]) == 6
        yield dict(rows=row["rows"], status="VERIFIED_INPUTS", kernels=kernels,
            aligned={k:compare(a,b) for k,a,b in zip(NAMES,z["aligned"],ref["outputs"])},
            mature={k:compare(a,b) for k,a,b in zip(NAMES[:1]+NAMES[2:],z["native"],
                                                     ref["outputs"][:1]+ref["outputs"][2:])})


if __name__ == "__main__":
    a100 = Path(sys.argv[1]).read_text().splitlines()
    local = Path(__file__).with_name("receipt.log").read_text().splitlines()
    for result in compare_receipts(a100, local):
        print(json.dumps(result, allow_nan=False))
