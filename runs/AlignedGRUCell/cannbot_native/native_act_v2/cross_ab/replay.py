"""Two frozen weight arms, one invocation of the same production inference per arm."""
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import qlib
import torch
import torch_npu
from qlib.backtest import backtest
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.model import npu_rnn
from qlib.contrib.model.infer_utils import InferTensorCache
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML

ROOT = Path("/workspace/gru_alignment")
CONFIG = ROOT / "GRU-N01_qf3bn2t1/npu.yaml"
MANIFEST = ROOT / "native_bias.cILeeL/share_native_act_v2.Q4bNbi/manifest.json"
CHECKPOINTS = (
    ("A", "gspec16_trainonly", "de447b0b0e1f415989dd434e26eaaba1",
     "ef1129cde5865133bb86ba205e1179a96a6288fd3fc26276a4ea45d1088c67c0",
     "63c408608847bdbc07ce826af628ba2b101d28e462d40b417e2bcfa5e0682fb2"),
    ("B", "native_act_v2_qrun.5f9BpE", "eae4ed756d184e39b4b4af697b175ffd",
     "a61949ac0d47706434dfb2a583b0473142f6e6aea2241aed042345fc3d0bdbdb",
     "7cb432f27bdebc3472a8d821b3a719667f05166f90115207d526a61957c5315f"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def named_sha(net):
    digest = hashlib.sha256()
    for name, value in net.state_dict().items():
        digest.update(name.encode() + bytes(1) + value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def stats(a, b):
    delta = a.to_numpy(dtype=np.float64) - b.to_numpy(dtype=np.float64)
    return dict(rms=float(np.sqrt(np.mean(delta**2))), max_abs=float(np.max(np.abs(delta))),
                unequal=int(np.count_nonzero(delta)))


def rank(series):
    # Original backtest sees this same sequence of values and index order.
    return series.groupby(level="datetime", sort=False).rank(method="first", ascending=False)


def emit(tag, **row):
    print(tag, json.dumps(row, allow_nan=False), flush=True)


def main():
    assert sha(CONFIG) == "26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5"
    assert sha(Path(inspect.getfile(npu_rnn))) == "c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb"
    frozen = ROOT / "native_bias.cILeeL/frozen_qlib/GRU_NPU.py"
    assert sha(frozen) == "c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594"
    load("qlib.contrib.model.GRU_NPU", frozen)
    assert sha(MANIFEST) == "73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce"
    manifest = json.loads(MANIFEST.read_text())
    assert all(Path(f).name == f and sha(MANIFEST.with_name(f)) == h for f, h in manifest["files"].items())
    cell = load("cross_cell", MANIFEST.with_name(manifest["wrapper"]))
    projection = ROOT / "gspec16_trainonly/candidates.py"
    assert sha(projection) == "37137232966e97bb386e58d8d40c87c0a9c6c87bdf70e289cced2ae768c52304"
    mixed = load("cross_projection", projection).mixed_fused_layer

    cfg = YAML(typ="safe").load(CONFIG)
    qlib.init(**cfg["qlib_init"])
    ds = init_instance_by_config(cfg["task"]["dataset"])
    test = ds.prepare("test", col_set=["feature", "label"], data_key="infer")
    test.config(fillna_type="ffill+bfill")
    identity = hashlib.sha256()
    for start in range(0, len(test), 1024):
        block = np.ascontiguousarray(test[np.arange(start, min(start + 1024, len(test)))], dtype="<f8")
        block[np.isnan(block)] = np.nan
        identity.update(block.tobytes())
    assert identity.hexdigest() == "41dbd1fcffd7df5229ace1afc73669d1243e89941b50fe98545eb28ecc2536fb"
    preds = {}
    originals = {}
    common_label = None
    pending = []
    for arm, folder, rid, file_sha, state_sha in CHECKPOINTS:
        [art] = (ROOT / folder).glob(f"mlruns/*/{rid}/artifacts")
        assert sha(art / "params.pkl") == file_sha
        model = pd.read_pickle(art / "params.pkl")
        model.device = torch.device("npu:0")
        net = model.GRU_model.to(model.device).eval()
        model._infer_cache = InferTensorCache()
        assert not model.use_fp16 and model.pred_batch_size == 16000 and named_sha(net) == state_sha

        coverage = []
        calls = 0

        def shared(*args):
            nonlocal calls
            assert not torch.is_grad_enabled() and not torch.npu.matmul.allow_hf32
            calls += 1
            return cell.forward(*args)

        def layer(*args):
            coverage.append(len(args[0]))
            assert not torch.npu.matmul.allow_hf32
            return mixed(*args)

        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.monotonic()
        with patch.object(npu_rnn, "gru_layer_forward", layer), patch.object(torch.ops.aten, "_thnn_fused_gru_cell", shared):
            pred = model.predict(ds)
        torch.npu.synchronize()
        seconds = time.monotonic() - start
        assert coverage == [16000] * 32 + [5207] * 2 and calls == 680
        assert named_sha(net) == state_sha and not torch.npu.matmul.allow_hf32
        original = pd.read_pickle(art / "pred.pkl").iloc[:, 0]
        label = pd.read_pickle(art / "label.pkl").iloc[:, 0]
        if common_label is None:
            common_label = label
        assert label.equals(common_label)
        assert len(pred) == 261207 and pred.index.equals(test.get_index()) and pred.index.equals(original.index)
        assert pred.dtype == np.float32 and np.isfinite(pred).all()
        ic, ric = calc_ic(pred, label)
        old_ic, old_ric = calc_ic(original, label)
        ranks, old_ranks = rank(pred), rank(original)
        tie_rank = lambda s: s.groupby(level="datetime", sort=False).rank(method="min", ascending=False)
        ties_changed = (tie_rank(pred) != tie_rank(original)).any()
        daily = pd.DataFrame({"ic": ic, "rank_ic": ric, "old_ic": old_ic, "old_rank_ic": old_ric,
                              "rank_changed": (ranks != old_ranks).groupby(level="datetime").sum(),
                              "top50_changed": ((ranks <= 50) != (old_ranks <= 50)).groupby(level="datetime").any()})
        assert len(daily) == 871
        path = Path(f"{arm}_pred.pkl")
        pred.to_pickle(path)
        daily.to_pickle(f"{arm}_daily.pkl")
        metrics = {"IC": ic.mean(), "ICIR": ic.mean() / ic.std(),
                   "Rank IC": ric.mean(), "Rank ICIR": ric.mean() / ric.std()}
        emit("ARM", arm=arm, recorder=rid, checkpoint_named_sha=state_sha, calls=calls,
             predictions=len(pred), days=len(daily), seconds=seconds, peak_bytes=torch.npu.max_memory_allocated(),
             pred_sha=sha(path), metrics={k: str(v) for k, v in metrics.items()},
             versus_own_archived=stats(pred, original), ic_delta=stats(ic, old_ic), rank_ic_delta=stats(ric, old_ric),
             rank_days=int((daily.rank_changed > 0).sum()), rank_rows=int(daily.rank_changed.sum()),
             top50_days=int(daily.top50_changed.sum()), tie_ranks_changed=bool(ties_changed))
        if daily.rank_changed.any() or ties_changed:
            pending.append((arm, pred))
        else:
            emit("BACKTEST", arm=arm, reused=True)
        preds[arm] = pred
        originals[arm] = original

    emit("SAME_INFERENCE_WEIGHT_DELTA", **stats(preds["B"], preds["A"]))
    emit("ORIGINAL_INFERENCE_WEIGHT_DELTA", **stats(originals["B"], originals["A"]))
    emit("PREDICTION_INTERACTION", **stats(preds["B"].astype(float) - originals["B"],
                                            preds["A"].astype(float) - originals["A"]))
    for arm, pred in pending:
        pc = copy.deepcopy(cfg["port_analysis_config"])
        pc["strategy"]["kwargs"]["signal"] = pred.to_frame("score")
        executor = pc.get("executor") or {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                                          "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
        t = time.monotonic()
        port, indicator = backtest(executor=executor, strategy=pc["strategy"], **pc["backtest"])
        report, positions = port["1day"]
        assert len(report) == 871
        pd.to_pickle((report, positions, indicator), f"{arm}_business.pkl")
        metrics = {}
        gross = report["return"] - report["bench"]
        for kind, values in (("without", gross), ("with", gross - report["cost"])):
            metrics.update({f"1day.excess_return_{kind}_cost.{k}": str(v)
                            for k, v in risk_analysis(values, freq="1day")["risk"].items()})
        emit("BACKTEST", arm=arm, reused=False, seconds=time.monotonic() - t, metrics=metrics)


if __name__ == "__main__":
    main()
