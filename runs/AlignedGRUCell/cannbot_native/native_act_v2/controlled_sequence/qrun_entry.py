"""Frozen GSPEC-16 experiment with the sole L1 recurrent training-policy change."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter
from unittest.mock import patch

from l1_recurrent_fp32 import mixed_fused_layer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(event, **info):
    print("L1_FP32", json.dumps(dict(event=event, **info), allow_nan=False), flush=True)


def main():
    assert os.environ.get("MODEL_DEVICE_QUEUE_OWNER") == "GRU"
    formal, source = map(lambda arg: Path(arg).resolve(), sys.argv[1:])
    assert digest(formal) == "cb4a1b424e4f79cd3dcaa17855a323f7bbd21407c2c3e9ff806ea066f3fee844"
    assert digest(formal.with_name("candidates.py")) == "37137232966e97bb386e58d8d40c87c0a9c6c87bdf70e289cced2ae768c52304"
    assert digest(Path(__file__).with_name("l1_recurrent_fp32.py")) == "9f7f352a94207c7ecbd309ac388ff61a463b55f6351164fdf98ac998df075b33"
    assert digest(source) == "c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594"
    sys.path.insert(0, str(formal.parent))
    import torch
    import candidates
    import qlib.contrib.model
    from qlib.workflow.record_temp import PortAnaRecord

    assert Path(candidates.__file__).resolve() == formal.with_name("candidates.py")
    spec = importlib.util.spec_from_file_location("qlib.contrib.model.GRU_NPU", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = module.GRU_NPU
    layer_calls = {20: 0, 64: 0}
    evaluations = 0

    def training_layer(x, wi, wh, bi, bh):
        layer_calls[wi.shape[1]] += 1
        return mixed_fused_layer(x, wi, wh, bi, bh)

    def evaluate(self, *args, **kwargs):
        nonlocal evaluations
        start = perf_counter()
        result = original_evaluate(self, *args, **kwargs)
        epoch, phase = divmod(evaluations, 2)
        evaluations += 1
        report("mse", epoch=epoch, split=("train_eval", "valid")[phase],
               mse=float(result[0]), score=float(result[1]), seconds=perf_counter() - start)
        return result

    def timed(method, stage):
        def wrapped(*args, **kwargs):
            start = perf_counter()
            result = method(*args, **kwargs)
            report("stage", name=stage, seconds=perf_counter() - start)
            if stage == "fit":
                h = hashlib.sha256()
                for name, tensor in args[0].GRU_model.state_dict().items():
                    h.update(name.encode() + bytes(1) + tensor.detach().cpu().contiguous().numpy().tobytes())
                report("checkpoint", named_sha256=h.hexdigest())
            return result
        return wrapped

    original_evaluate = model.test_epoch
    report("identity", candidate="GSPEC-16-L1RecurrentFP32-TrainOnly",
           formal_sha=digest(formal), candidate_sha=digest(Path(__file__).with_name("l1_recurrent_fp32.py")),
           device_mode="fifo", eval_and_inference="GSPEC-16")
    # The immutable formal wrapper calls candidates.mixed_fused_layer only in train.
    with patch.object(candidates, "mixed_fused_layer", training_layer), \
         patch.object(model, "test_epoch", evaluate), \
         patch.object(model, "fit", timed(model.fit, "fit")), \
         patch.object(model, "predict", timed(model.predict, "predict")), \
         patch.object(PortAnaRecord, "generate", timed(PortAnaRecord.generate, "backtest")):
        runpy.run_path(str(formal), run_name="__main__")
    assert layer_calls[20] == layer_calls[64] > 0 and evaluations % 2 == 0
    assert not torch.npu.matmul.allow_hf32
    report("complete", train_layer_calls=layer_calls, eval_calls=evaluations)


if __name__ == "__main__":
    main()
