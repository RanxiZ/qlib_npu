"""Score fixed input, saved-state and reduction identity separately."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from compare_a100 import NAMES, compare


def json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def main():
    rows = json_rows(Path(sys.argv[1]))
    events = {r["event"]: r for r in rows if "event" in r}
    task = events["task_exit"]
    assert task["code"] == 0 and not task["tainted"] and not task["timed_out"]
    ticket = events["lease_acquired"]["ticket"]
    assert ticket == events["lease_released"]["ticket"]

    references = {r["rows"]: r for r in json_rows(HERE.parents[2] / "a100_native_receipt.log")}
    other = {r["rows"]: r for r in json_rows(HERE.parents[2] / "a100_comparison.jsonl")}
    static = (HERE.parent.parent / "a100_boundary_receipt.log").read_text().splitlines()
    boundary = json.loads(static[static.index("GRU_N_BOUNDARY_BEGIN") + 1])
    report = {"ticket": ticket, "queue_wait_seconds": events["lease_acquired"]["queue_wait_seconds"],
              "task_seconds": task["task_seconds"], "shapes": {}}
    names = ("r", "z", "n", "y")
    for r in (r for r in rows if "rows" in r):
        n = r["rows"]
        a100 = references[n]
        assert r["inputs"] == a100["inputs"] and a100["evidence"] == "PyTorch CUDA fused cell"
        paths = {"old_shared": other[n]["aligned"], "mature_archived": other[n]["mature"]}
        for tag, candidate in r["paths"].items():
            output = {name: compare(x, y) for name, x, y in zip(NAMES, candidate["outputs"], a100["outputs"])}
            assert len(candidate["outputs"]) == len(NAMES)
            paired = output["workspace"]["full_sha_match"]
            diag = {}
            for projection, bias in (("di", "dbi"), ("dg", "dbg")):
                same = output[projection]["full_sha_match"]
                diag[bias] = {"reduction_input_same": same,
                              "bias_output_same": output[bias]["full_sha_match"],
                              "independent_reduction_drift": not output[bias]["full_sha_match"] if same else None}
            paths[tag] = {"a100": output, "saved_state_identical": paired, "bias": diag,
                          "fwd_bwd_us": candidate["fwd_bwd_us"]}
            if n == 800:
                assert boundary["inputs"] == r["inputs"]
                positions = [k * (n * 64 - 1) // 31 for k in range(32)]
                assert boundary["coords"] == positions
                indices = [0, 1, 2, 5]
                paths[tag]["gate_bit_matches"] = {
                    name: sum(c == ref[i] for c, ref in zip(observed, boundary["native"]))
                    for name, i, observed in zip(names, indices, candidate["gate_bits"])
                }
        report["shapes"][n] = paths
    assert set(report["shapes"]) == {800, 16000, 5207}
    witness = [r for r in rows if r.get("backend") == "npu"]
    assert len(witness) == 1
    expected = json.loads((HERE.parent / "same_state_vjp/input_identity.json").read_text())
    assert witness[0]["inputs"] == expected
    report["synthetic_same_state_npu_witness"] = witness[0]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
