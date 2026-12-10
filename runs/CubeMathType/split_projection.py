"""GSPEC-16 inference-only L0 comparison using per-call aclnnMm."""
import copy
import ctypes as c
import hashlib
import inspect
import json
import statistics
import time
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np
import pandas as pd
import qlib
import torch
import torch_npu
from qlib.backtest import backtest
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.model import npu_rnn
from qlib.contrib.model.infer_utils import InferTensorCache, to_infer_device
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
from torch.nn.functional import linear

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def emit(tag, **values):
    print(tag, json.dumps(values, allow_nan=False), flush=True)

class DirectMm:
    """ND descriptors preserve the true transposed weight view."""
    def __init__(self):
        self.acl = c.CDLL('libnnopbase.so')
        self.op = c.CDLL('libopapi.so')
        ptr, u64, i64, i32 = c.c_void_p, c.c_uint64, c.c_int64, c.c_int32
        self.acl.aclCreateTensor.argtypes = [c.POINTER(i64), u64, i32, c.POINTER(i64), i64, i32, c.POINTER(i64), u64, ptr]
        self.acl.aclCreateTensor.restype = ptr
        self.acl.aclDestroyTensor.argtypes = [ptr]
        self.op.aclnnMmGetWorkspaceSize.argtypes = [ptr, ptr, ptr, c.c_int8, c.POINTER(u64), c.POINTER(ptr)]
        self.op.aclnnMm.argtypes = [ptr, u64, ptr, ptr]

    def __call__(self, x, weight, bias, mode):
        assert x.dtype == weight.dtype == bias.dtype == torch.float32
        assert x.device.type == 'npu' and weight.is_contiguous()
        left = x.contiguous().view(-1, 20)
        out = torch.empty((left.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
        handles = []
        try:
            vec = c.c_int64 * 2
            for view, storage in ((left, left), (weight.T, weight), (out, out)):
                handle = self.acl.aclCreateTensor(vec(*view.shape), 2, 0, vec(*view.stride()), 0, 2,
                                                  vec(*storage.shape), 2, storage.data_ptr())
                if not handle:
                    raise RuntimeError('aclCreateTensor returned null')
                handles.append(handle)
            size, executor = c.c_uint64(), c.c_void_p()
            rc = self.op.aclnnMmGetWorkspaceSize(*handles, mode, c.byref(size), c.byref(executor))
            if rc:
                raise RuntimeError(f'aclnnMm workspace mode={mode} rc={rc}')
            workspace = torch.empty(size.value, dtype=torch.uint8, device=x.device)
            stream = torch.npu.current_stream().npu_stream
            rc = self.op.aclnnMm(workspace.data_ptr(), size, executor, stream)
            if rc:
                raise RuntimeError(f'aclnnMm execution mode={mode} rc={rc}')
            return (out + bias).view(*x.shape[:-1], weight.shape[0])
        finally:
            for handle in handles:
                self.acl.aclDestroyTensor(handle)

def named_sha(net):
    digest = hashlib.sha256()
    for name, value in net.state_dict().items():
        digest.update(name.encode() + bytes(1) + value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

def prefix(value, places):
    return str(Decimal(value).quantize(Decimal(1).scaleb(-places), rounding=ROUND_DOWN))

def main():
    root = Path('/workspace/gru_alignment')
    cfg_path = root / 'GRU-N01_qf3bn2t1/npu.yaml'
    recorder = 'de447b0b0e1f415989dd434e26eaaba1'
    art, = (root / 'gspec16_trainonly').glob(f'mlruns/*/{recorder}/artifacts')
    assert sha(cfg_path) == '26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
    assert sha(art/'params.pkl') == 'ef1129cde5865133bb86ba205e1179a96a6288fd3fc26276a4ea45d1088c67c0'
    cfg = YAML(typ='safe').load(cfg_path)
    qlib.init(**cfg['qlib_init'])
    ds = init_instance_by_config(cfg['task']['dataset'])
    model = pd.read_pickle(art/'params.pkl')
    model.device = torch.device('npu:0')
    net = model.GRU_model.to(model.device).eval()
    model._infer_cache = InferTensorCache()
    w, bias = net.rnn.weight_ih_l0, net.rnn.bias_ih_l0
    before = named_sha(net)
    assert before == '63c408608847bdbc07ce826af628ba2b101d28e462d40b417e2bcfa5e0682fb2'
    native = npu_rnn.gru_layer_forward
    assert sha(Path(inspect.getfile(native))) == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    assert sha(Path(inspect.getfile(type(model)))) == 'c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594'
    assert not model.use_fp16 and model.pred_batch_size == 16000
    assert torch.npu.matmul.cube_math_type is None and not torch.npu.matmul.allow_hf32
    test = ds.prepare('test', col_set=['feature', 'label'], data_key='infer')
    test.config(fillna_type='ffill+bfill')
    a = pd.read_pickle(art/'pred.pkl').iloc[:, 0]
    assert len(test) == 261207 and test.get_index().equals(a.index)
    label = pd.read_pickle(art/'label.pkl').iloc[:, 0]
    assert label.index.is_unique and a.index.is_unique
    emit("LABEL_INDEX", rows=len(label), overlap=len(label.index.intersection(a.index)))
    call = DirectMm()
    approved = []
    torch.set_num_threads(1)
    with torch.no_grad():
        for start, length in ((0, 16000), (256000, 5207)):
            # Mirror the production upload and feature selection for these batches.
            host = test[np.arange(start, start + length)]
            x = to_infer_device(host[:, :, :-1], model.device)
            assert x.shape == (length, 20, 20)
            ids = torch.linspace(0, length*20-1, 4096, dtype=torch.long)
            ref = x.detach().cpu().reshape(-1,20)[ids].double() @ w.cpu().double().T + bias.cpu().double()
            stats = {}
            for name, fn in (('linear', lambda: linear(x,w,bias)),
                             ('split0', lambda: call(x,w,bias,0)),
                             ('split4', lambda: call(x,w,bias,4))):
                times = []
                for i in range(8):
                    torch.npu.synchronize()
                    t = time.perf_counter_ns()
                    result = fn()
                    torch.npu.synchronize()
                    if i >= 3:
                        times.append((time.perf_counter_ns()-t)/1000)
                assert result.shape == (length,20,192) and result.dtype == torch.float32
                value = result.cpu().contiguous()
                assert torch.isfinite(value).all()
                err = value.reshape(-1,192)[ids].double()-ref
                stats[name] = dict(rms=err.square().mean().sqrt().item(), max=err.abs().max().item(),
                                   sha=hashlib.sha256(value.numpy().tobytes()).hexdigest(),
                                   median_us=statistics.median(times))
            improved = stats['split4']['rms'] < stats['linear']['rms']
            different = stats['split4']['sha'] != stats['split0']['sha']
            approved.append(improved and different)
            emit('PREFLIGHT', start=start, length=length, stride=list(x.stride()), modes=stats,
                 gain_over_frozen=improved, distinct_from_split0=different)
    assert before == named_sha(net)
    if not all(approved):
        emit('STOP_LOCAL_GATE', reason='No distinct RMS gain over frozen biased Linear on both production shapes')
        return

    coverage = []
    def project(x, weight, bias):
        permit = weight.shape[1] == 64
        torch.npu.matmul.allow_hf32 = permit
        if weight is w:
            coverage.append(len(x))
            return call(x, weight, bias, 4)
        return linear(x, weight, bias)
    mixed = FunctionType(native.__code__, dict(native.__globals__, F=SimpleNamespace(linear=project)))
    def scoped(*args, **kwargs):
        try:
            return mixed(*args, **kwargs)
        finally:
            torch.npu.matmul.allow_hf32 = False
    npu_rnn.gru_layer_forward = scoped
    torch.npu.reset_peak_memory_stats()
    t = time.monotonic()
    b = model.predict(ds)
    torch.npu.synchronize()
    elapsed = time.monotonic()-t
    assert coverage == [16000]*16 + [5207]
    assert b.index.equals(a.index) and b.dtype == a.dtype == np.float32 and np.isfinite(b).all()
    assert before == named_sha(net)
    assert torch.npu.matmul.cube_math_type is None and not torch.npu.matmul.allow_hf32
    b.to_pickle('candidate_pred.pkl')
    emit('PREDICTION', seconds=elapsed, peak_bytes=torch.npu.max_memory_allocated(), batches=coverage,
         params_unchanged=True, rows=len(b))
    ic, ric = calc_ic(b,label)
    assert len(ic) == len(ric) == 871
    metrics = {k: str(float(v)) for k,v in zip(('IC','ICIR','Rank IC','Rank ICIR'),
               (ic.mean(),ic.mean()/ic.std(),ric.mean(),ric.mean()/ric.std()))}
    ref = json.loads(Path('reference.json').read_text())['metrics']
    signal = {k:[prefix(v,n)==prefix(ref[k],n) for n in range(4,9)] for k,v in metrics.items()}
    emit('SIGNAL', raw=metrics, passes=signal)
    if not all(v[0] for v in signal.values()):
        emit('STOP_SIGNAL_GATE')
        return
    if a.values.tobytes() == b.values.tobytes():
        emit('IDENTICAL')
        return
    pc = copy.deepcopy(cfg['port_analysis_config'])
    pc['strategy']['kwargs']['signal'] = b.to_frame('score')
    executor = pc.get('executor') or {'class':'SimulatorExecutor', 'module_path':'qlib.backtest.executor',
                                           'kwargs':dict(time_per_step='day', generate_portfolio_metrics=True)}
    t = time.monotonic()
    port, _ = backtest(executor=executor, strategy=pc['strategy'], **pc['backtest'])
    report, _ = port['1day']
    assert len(report) == 871
    report.to_pickle('candidate_backtest.pkl')
    for cost, series in (('without',report['return']-report['bench']),
                         ('with',report['return']-report['bench']-report['cost'])):
        metrics.update({f'1day.excess_return_{cost}_cost.{k}':str(float(v))
                        for k,v in risk_analysis(series,freq='1day')['risk'].items()})
    emit('BACKTEST', seconds=time.monotonic()-t, metrics=metrics)

if __name__ == '__main__':
    main()
