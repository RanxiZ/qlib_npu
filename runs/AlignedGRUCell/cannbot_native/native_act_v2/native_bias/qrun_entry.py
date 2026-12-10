"""Deferred research qrun: reuse GSPEC-16 as is, replacing the train cell only."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter_ns
from unittest.mock import patch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("formal", type=Path, help="the unmodified GSPEC-16 formal.py")
    cli.add_argument("manifest", type=Path, help="the admitted NativeAct-V2 version manifest")
    cli.add_argument("sha256", help="frozen manifest SHA-256")
    cli.add_argument("--model-source", type=Path, required=True,
                     help="the frozen GRU_NPU.py for this process only")
    args = cli.parse_args()
    if os.environ.get("MODEL_DEVICE_QUEUE_OWNER") != "GRU":
        raise SystemExit("A separately authorized GRU FIFO lease is required")
    formal, manifest_path = args.formal.resolve(), args.manifest.resolve()
    assert digest(formal) == "cb4a1b424e4f79cd3dcaa17855a323f7bbd21407c2c3e9ff806ea066f3fee844"
    assert digest(formal.with_name("candidates.py")) == "37137232966e97bb386e58d8d40c87c0a9c6c87bdf70e289cced2ae768c52304"
    assert digest(manifest_path) == args.sha256
    manifest = json.loads(manifest_path.read_text())
    assert manifest["scope"] == "aten-gru-cell-fp32-h64" and manifest["version"] == "NativeAct-V2"
    for name, expected in manifest["files"].items():
        assert Path(name).name == name and digest(manifest_path.with_name(name)) == expected

    sys.path.insert(0, str(formal.parent))
    import torch
    import candidates
    import qlib.contrib.model

    model = args.model_source.resolve()
    assert digest(model) == "c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594"
    model_spec = importlib.util.spec_from_file_location("qlib.contrib.model.GRU_NPU", model)
    model_module = importlib.util.module_from_spec(model_spec)
    sys.modules[model_spec.name] = model_module
    model_spec.loader.exec_module(model_module)
    model_class = model_module.GRU_NPU
    records = {"calls": 0, "host_ns": 0, "train_eval_ns": 0, "valid_ns": 0}
    phase = {"evaluations": 0}

    def report(event, **values):
        print("NATIVE_ACT", json.dumps(dict(event=event, **values), allow_nan=False), flush=True)

    def observe_evaluation(method):
        def wrapped(self, *inputs, **kwargs):
            start = perf_counter_ns()
            result = method(self, *inputs, **kwargs)
            i = phase["evaluations"]
            phase["evaluations"] += 1
            name = "train_eval" if i % 2 == 0 else "valid"
            records[name + "_ns"] += perf_counter_ns() - start
            report("mse", epoch=i // 2, split=name, mse=float(result[0]), score=float(result[1]))
            return result
        return wrapped

    def timed(method, name):
        def wrapped(*inputs, **kwargs):
            start = perf_counter_ns()
            result = method(*inputs, **kwargs)
            report("stage", name=name, seconds=(perf_counter_ns() - start) / 1e9)
            if name == "fit":
                hash_state = hashlib.sha256()
                for key, value in inputs[0].GRU_model.state_dict().items():
                    hash_state.update(key.encode() + bytes(1) + value.detach().cpu().numpy().tobytes())
                report("checkpoint", named_sha256=hash_state.hexdigest())
            return result
        return wrapped

    spec = importlib.util.spec_from_file_location("gru_native_act_v2", manifest_path.with_name(manifest["wrapper"]))
    cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell)
    baseline = candidates.mixed_fused_layer

    def bounded_call(*inputs):
        start = perf_counter_ns()
        value = cell.AlignedGRUCell.apply(*inputs)
        records["host_ns"] += perf_counter_ns() - start
        records["calls"] += 1
        return value, None

    def train_layer(*inputs, **kwargs):
        with patch.object(torch.ops.aten, "_thnn_fused_gru_cell", bounded_call):
            return baseline(*inputs, **kwargs)

    assert Path(candidates.__file__).resolve() == formal.with_name("candidates.py")
    # Formal GSPEC-16 only reads this symbol during first import and uses it during train.
    from qlib.workflow.record_temp import PortAnaRecord
    with patch.object(candidates, "mixed_fused_layer", train_layer), \
         patch.object(model_class, "test_epoch", observe_evaluation(model_class.test_epoch)), \
         patch.object(model_class, "fit", timed(model_class.fit, "fit")), \
         patch.object(model_class, "predict", timed(model_class.predict, "predict")), \
         patch.object(PortAnaRecord, "generate", timed(PortAnaRecord.generate, "backtest")):
        try:
            runpy.run_path(str(formal), run_name="__main__")
        finally:
            report("cell_cost", **records)


if __name__ == "__main__":
    main()
