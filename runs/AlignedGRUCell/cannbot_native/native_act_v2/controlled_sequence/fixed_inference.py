"""One same-weight replay. Change only the original production L1 recurrent Linear."""
import copy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType, SimpleNamespace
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
RUN = ROOT / "l1_recurrent_fp32_qrun.QAhB0v"
RECORDER = "de02df53b86e40a4b74df2114433e0e7"
CONFIG = ROOT / "GRU-N01_qf3bn2t1/npu.yaml"
PARAM_SHA = "5bdeebc6d28f8323e198348f68fe192bf679c7dafa504e4a5ebf34d2e2931948"
NAMED_SHA = "be104b441625dcefdf45679104b6eaffb86fbf905ad6c353f78070761d46074c"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def named_sha(net):
    h = hashlib.sha256()
    for key, x in net.state_dict().items():
        h.update(key.encode() + bytes(1) + x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def emit(tag, **row):
    print("RESULT", tag, json.dumps(row, allow_nan=False), flush=True)


def delta_stats(new, old):
    z = new.to_numpy(dtype=np.float64) - old.to_numpy(dtype=np.float64)
    a = abs(z)
    return dict(changed=int(np.count_nonzero(z)), signed_mean=float(z.mean()),
                mae=float(a.mean()), rms=float(np.sqrt(np.mean(z*z))),
                max_abs=float(a.max()), p99=float(np.quantile(a, .99, method="inverted_cdf")))


def indicator_frames(obj, keys):
    return {d: pd.DataFrame({k: pd.Series(np.asarray(row.data[k].data), index=row.data[k].index.tolist())
                             for k in keys}).sort_index()
            for d, row in obj.order_indicator_his.items()}


def compare_business(before, after, old_rank, new_rank):
    cr, cp, ci = before
    dr, dp, di = after
    days = cr.index
    assert dr.index.equals(days) and len(days) == 871 and days.is_unique
    assert set(cp) == set(dp) == set(days) and cr["bench"].equals(dr["bench"])
    def span(items):
        return dict(days=len(items), first=str(items[0].date()) if items else None)
    def quantities(pos):
        return {k: float(pos.get_stock_amount(k)) for k in pos.get_stock_list()}
    qty, members = [], []
    for d in days:
        a, b = quantities(cp[d]), quantities(dp[d])
        if a != b:
            qty.append(d)
        if a.keys() != b.keys():
            members.append(d)
    paths = dict(holdings=span(members), holding_quantities=span(qty))
    gross_c, gross_d = cr["return"]-cr["bench"], dr["return"]-dr["bench"]
    for name, keys in [("orders", ("amount", "trade_dir")),
                       ("fills", ("deal_amount", "trade_dir", "trade_price"))]:
        a, b = indicator_frames(ci, keys), indicator_frames(di, keys)
        changed = [d for d in sorted(a.keys() | b.keys()) if d not in a or d not in b or not a[d].equals(b[d])]
        paths[name] = span(changed)
        if name == "fills" and changed:
            d = changed[0]
            # Restrict the witness to instruments with different executed rows.
            da, db = [f.get(d, pd.DataFrame(columns=keys)) for f in (a, b)]
            prior = days[days < d]
            signal = prior[-1] if len(prior) else None
            ra = old_rank.loc[signal] if signal in old_rank.index.get_level_values("datetime") else {}
            rb = new_rank.loc[signal] if signal in new_rank.index.get_level_values("datetime") else {}
            def row(frame, code):
                if code not in frame.index:
                    return None
                return [str(x) for x in frame.loc[code, list(keys)]]
            detail = []
            for code in sorted(set(da.index) | set(db.index)):
                c, e = row(da, code), row(db, code)
                if c != e:
                    detail.append(dict(code=str(code), C=c, D=e, ranks=[
                        str(ra.get(code)) if code in ra else None,
                        str(rb.get(code)) if code in rb else None]))
            paths["first_fill_witness"] = dict(trade_day=str(d.date()),
                       prior_report_day=str(signal.date()) if signal is not None else None,
                       columns=keys, changed=detail[:12], changed_count=len(detail))
    return paths, dict(gross=delta_stats(gross_d, gross_c), net=delta_stats(
        gross_d-dr["cost"], gross_c-cr["cost"]), cost=delta_stats(dr["cost"], cr["cost"]))


def main():
    start = time.monotonic()
    assert os.environ.get("MODEL_DEVICE_QUEUE_OWNER") == "GRU"
    assert sha(CONFIG) == "26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5"
    formal = ROOT / "gspec16_trainonly/formal.py"
    assert sha(formal) == "cb4a1b424e4f79cd3dcaa17855a323f7bbd21407c2c3e9ff806ea066f3fee844"
    native = npu_rnn.gru_layer_forward
    assert sha(Path(inspect.getfile(native))) == "c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb"
    frozen = ROOT / "native_bias.cILeeL/frozen_qlib/GRU_NPU.py"
    assert sha(frozen) == "c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594"
    spec = importlib.util.spec_from_file_location("qlib.contrib.model.GRU_NPU", frozen)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    [art] = RUN.glob(f"mlruns/*/{RECORDER}/artifacts")
    assert sha(art/"params.pkl") == PARAM_SHA
    assert sha(art/"pred.pkl") == "f512276bca819112234dff1cc36f6633348cd9937fe2020be244d1649af2ba85"
    folder = art/"portfolio_analysis"
    assert sha(folder/"report_normal_1day.pkl") == "ccb1409508ffa88b48666b18ca389ba08d0f37b614b054135ad14c007c39d3f8"
    model = pd.read_pickle(art/"params.pkl")
    model.device = torch.device("npu:0")
    net = model.GRU_model.to(model.device).eval()
    model._infer_cache = InferTensorCache()
    assert named_sha(net) == NAMED_SHA and model.pred_batch_size == 16000 and not model.use_fp16
    cfg = YAML(typ="safe").load(CONFIG)
    qlib.init(**cfg["qlib_init"])
    ds = init_instance_by_config(cfg["task"]["dataset"])
    test = ds.prepare("test", col_set=["feature", "label"], data_key="infer")
    test.config(fillna_type="ffill+bfill")
    h = hashlib.sha256()
    for i in range(0, len(test), 1024):
        block = np.ascontiguousarray(test[np.arange(i, min(i+1024, len(test)))], dtype="<f8")
        block[np.isnan(block)] = np.nan
        h.update(block.tobytes())
    assert h.hexdigest() == "41dbd1fcffd7df5229ace1afc73669d1243e89941b50fe98545eb28ecc2536fb"
    c = pd.read_pickle(art/"pred.pkl").iloc[:, 0]
    label = pd.read_pickle(art/"label.pkl").iloc[:, 0]
    usage, coverage = {}, []
    def layer(x, wi, wh, bi, bh):
        width = wi.shape[1]
        assert width in (20, 64) and not torch.is_grad_enabled() and not torch.npu.matmul.allow_hf32
        coverage.append([len(x), width])
        def project(a, weight, bias):
            recurrent = weight is wh
            assert weight is (wh if recurrent else wi)
            permit = weight.shape[1] == 64 and not (width == 64 and recurrent)
            torch.npu.matmul.allow_hf32 = permit
            key = f"{width}/{a.ndim}/{permit}"
            usage[key] = usage.get(key, 0) + 1
            return torch.nn.functional.linear(a, weight, bias)
        local = FunctionType(native.__code__, dict(native.__globals__, F=SimpleNamespace(linear=project)))
        try:
            return local(x, wi, wh, bi, bh)
        finally:
            torch.npu.matmul.allow_hf32 = False
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    predict_start = time.monotonic()
    with patch.object(npu_rnn, "gru_layer_forward", layer):
        d = model.predict(ds)
    torch.npu.synchronize()
    prediction_seconds = time.monotonic() - predict_start
    assert coverage == [[16000,20],[16000,64]]*16 + [[5207,20],[5207,64]]
    assert usage == {"20/3/False":17,"20/2/True":340,"64/3/True":17,"64/2/False":340}
    assert named_sha(net) == NAMED_SHA and not torch.npu.matmul.allow_hf32
    assert len(d) == 261207 and d.index.equals(test.get_index()) and d.index.equals(c.index)
    assert d.dtype == np.float32 and np.isfinite(d.to_numpy()).all()
    d.to_frame("score").to_pickle("D_prediction.pkl")
    r = lambda s, method: s.groupby(level="datetime",sort=False).rank(method=method,ascending=False)
    cr, dr = r(c,"first"), r(d,"first")
    changed = cr.ne(dr)
    changes = delta_stats(d,c)
    emit("prediction", recorder=RECORDER, named_sha=NAMED_SHA, numpy_dtype=str(d.dtype),
         prediction_seconds=prediction_seconds, peak_bytes=torch.npu.max_memory_allocated(),
         usage=usage, ordered_rows=len(d), prediction_sha=sha(Path("D_prediction.pkl")),
         difference=changes, rank_rows=int(changed.sum()),
         rank_days=int(changed.groupby(level="datetime").any().sum()),
         top50_days=int(((cr<=50)!=(dr<=50)).groupby(level="datetime").any().sum()),
         tied_rank_changes=int(r(c,"min").ne(r(d,"min")).sum()))
    ic, ric = calc_ic(d,label)
    assert len(ic) == len(ric) == 871
    metrics = {"IC":str(ic.mean()),"ICIR":str(ic.mean()/ic.std()),"Rank IC":str(ric.mean()),
               "Rank ICIR":str(ric.mean()/ric.std())}
    if not changes["changed"]:
        metrics.update({f.name:f.read_text().splitlines()[-1].split()[1]
                        for f in (art.parent/"metrics").glob("1day.excess_return_*")})
        emit("business", reused=True, metrics=metrics, elapsed=time.monotonic()-start)
        return
    pc = copy.deepcopy(cfg["port_analysis_config"])
    pc["strategy"]["kwargs"]["signal"] = d.to_frame("score")
    executor = pc.get("executor") or {"class":"SimulatorExecutor","module_path":"qlib.backtest.executor",
                                      "kwargs":{"time_per_step":"day","generate_portfolio_metrics":True}}
    t = time.monotonic()
    port, indicator = backtest(executor=executor,strategy=pc["strategy"],**pc["backtest"])
    report, positions = port["1day"]
    bt = time.monotonic()-t
    info = indicator["1day"][1]
    pd.to_pickle((report, positions, info), "D_business.pkl")
    gross = report["return"]-report["bench"]
    for kind, series in [("without",gross),("with",gross-report["cost"])]:
        metrics.update({f"1day.excess_return_{kind}_cost.{k}":str(v)
                        for k,v in risk_analysis(series,freq="1day")["risk"].items()})
    old = tuple(pd.read_pickle(folder/f) for f in ("report_normal_1day.pkl","positions_normal_1day.pkl",
                                                   "indicators_normal_1day_obj.pkl"))
    path, risk_delta = compare_business(old,(report,positions,info),cr,dr)
    emit("business", reused=False, metrics=metrics, path=path, daily_delta=risk_delta,
         backtest_seconds=bt, elapsed=time.monotonic()-start, artifact_sha=sha(Path("D_business.pkl")))


if __name__ == "__main__":
    main()
