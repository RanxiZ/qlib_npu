"""Derive the RNN L1 backward evidence from previously returned scalar receipts."""
import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
FIELDS = ("weight_ih_l1", "weight_hh_l1")
ARMS = ("mspec07", "nativeact_v2", "l1_input_rna")

def load(path):
    return json.loads(path.read_text(), parse_float=Decimal)

def main():
    result = load(RUN / "rna_npu_result/summary_retry.json")
    assert result["completed"] and result["lease"]["ticket"] == 110
    real = result["real_first_endpoints"]["paired"]
    a0 = load(RUN / "result/summary.json")["records"]
    cohorts = {}
    for name in FIELDS:
        key = f"grad.before.rnn.{name}"
        rows = {arm: real[arm]["first_coordinate"][key] for arm in ARMS}
        assert len({row["reference"] for row in rows.values()}) == 1
        before = Decimal(rows["nativeact_v2"]["absolute"])
        after = Decimal(rows["l1_input_rna"]["absolute"])
        cohorts[name] = dict(first_coordinate=rows, absolute_error_growth=str(after - before),
                             candidate_to_nativeact_error_ratio=str(after / before),
                             native_split_vs_dual=a0["vjp_error"][0][f"d_{name}"])
    stages = {}
    for label, events in a0["vjp_dispatch"]:
        stages[label] = [[k for k in keys if "CUTLASS" in k.upper() or "splitK" in k
                          or "bp_GRU" in k] for name, shape, keys in events if name == "aten::_cudnn_rnn_backward"]
    reference = next(p for p in result["full_same_device_tensor_differences"] if p["reference"] == "nativeact_v2")
    propagation = [
        {name: {key: row["metrics"][name][key] for key in ("rms", "max", "reference_sha", "candidate_sha")}
         for name in ("gru1.input", "gru1.H", "grad.gru1.input")} for row in reference["steps"]
    ]
    assert propagation[0]["gru1.input"]["candidate_sha"] == propagation[0]["gru1.input"]["reference_sha"]
    assert propagation[0]["gru1.input"]["max"] == 0
    assert propagation[1]["gru1.input"]["rms"] > 0
    assert propagation[0]["grad.gru1.input"]["rms"] > 0
    assert len(stages["dual"]) == 1 and len(stages["split"]) == 2
    assert any("splitK" in k for event in stages["split"] for k in event)
    result = dict(source_ticket=110, coordinate_scope="one real-batch coordinate per gradient; actual real X and upstream differ across devices",
                  same_device_scope="candidate-to-baseline full tensors, not A100 errors",
                  selected_weights=cohorts, native_backward_associated_kernels=stages,
                  same_device_input_and_propagation=propagation,
                  same_device_weight_changes=[
                      {key: value for key, value in row["metrics"].items()
                       if key in {f"grad.before.rnn.{name}" for name in FIELDS}}
                      for pair in result["full_same_device_tensor_differences"]
                      if pair["reference"] == "nativeact_v2" for row in pair["steps"]],
                  attribution="UNKNOWN: native G, NPU exact gate gradients, and reduction grouping not saved together",
                  new_device_runs=0, new_cross_environment_reads=0)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))

if __name__ == "__main__":
    main()
