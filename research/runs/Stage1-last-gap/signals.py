"""Run on the NPU host with the archived production recorder."""
import hashlib, json, time
wall_started=time.perf_counter()
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch_npu, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model import npu_rnn
from qlib.contrib.model.pytorch_alstm_ts import to_infer_device, InferTensorCache
from qlib.contrib.eva.alpha import calc_ic

base=Path('/workspace/alstm_B_five_20261125')
art,=Path('/workspace/alstm_phase2/MSPEC16_full/mlruns').glob('*/61a079632b7549589e8d9fea0f266c42/artifacts')
cfg=YAML(typ='safe',pure=True).load((base/'seeded.yaml').read_text())
qlib.init(**cfg['qlib_init'])
sha=lambda b: hashlib.sha256(b).hexdigest()
assert sha((art/'params.pkl').read_bytes())=='c1720d469cca2f8096d6b2fa7c1585d5b18f849eab7747d337fd1155f33d182f'
from qlib.contrib.model import pytorch_alstm_ts as mod
assert sha(Path(mod.__file__).read_bytes())=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
assert sha((base/'seeded.yaml').read_bytes())=='5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
model=pd.read_pickle(art/'params.pkl')
net=model.ALSTM_model.to(model.device).eval()
assert net.rnn.num_layers==2 and model.pred_batch_size==16000 and not model.use_fp16 and not torch.npu.matmul.allow_hf32
test=init_instance_by_config(cfg['task']['dataset']).prepare('test',col_set=['feature','label'],data_key='infer')
test.config(fillna_type='ffill+bfill')
ix=test.get_index()
orig=pd.read_pickle(art/'pred.pkl').iloc[:,0]
label=pd.read_pickle(art/'label.pkl').iloc[:,0]
assert ix.equals(orig.index) and ix.is_unique and len(ix)==261207
assert label.index.is_unique and label.index.isin(ix).all()
label=label.reindex(ix)
def fingerprint():
    return sha(json.dumps({k:[str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())] for k,t in net.named_parameters()},sort_keys=True).encode())
finger=fingerprint()
assert finger=='01ae0ab3ae04b236035da3bffa77ac28811e79dc28fe71725bd5cbee2ce095f0'
assert sha(pd.util.hash_pandas_object(ix).values.tobytes())=='6df9e09f9480278ee0844442b7502a6667690d29f088f5859b3962ab2fcbd8ec'
assert model.seed==20261123 and isinstance(net.rnn,torch.nn.GRU) and net.rnn.hidden_size==64

assert not net.training and len(ix)%16000==5207
data=to_infer_device(test.to_numpy()[:,:,:-1],model.device,use_fp16=False,cache=InferTensorCache())
from first_layer import input_projection_only
with input_projection_only(npu_rnn,net.rnn,torch.npu.matmul),torch.no_grad():
    for start in (0,256000):
        assert np.array_equal(net(data[start:start+16000]).cpu().numpy().ravel(),orig.values[start:start+16000])
assert not torch.npu.matmul.allow_hf32
from collections import Counter
from torch.nn import functional as F
original_linear=F.linear
names={id(getattr(net.rnn,f'weight_{k}_l{i}')):f'L{i}.{k}' for i in range(2) for k in ('ih','hh')}
calls=Counter()
def observed(x,w,b=None):
    assert not torch.npu.matmul.allow_hf32
    calls[names.get(id(w),'other')]+=1
    return original_linear(x,w,b)
Path('candidate.started').touch(exist_ok=False)
print('CANDIDATE_START',finger,flush=True)
F.linear=observed
try:
    torch.npu.synchronize();torch.npu.reset_peak_memory_stats();started=time.perf_counter()
    with torch.no_grad():
        predictions=torch.cat([net(data[i:i+16000]) for i in range(0,len(ix),16000)]).cpu().numpy().ravel()
    torch.npu.synchronize();predict_seconds=time.perf_counter()-started
finally:
    F.linear=original_linear
assert not torch.npu.matmul.allow_hf32 and fingerprint()==finger
assert calls=={'L0.ih':17,'L0.hh':340,'L1.ih':17,'L1.hh':340,'other':68},calls
pred=pd.Series(predictions,index=ix,name='score')
assert np.isfinite(pred).all() and len(pred)==261207
ic,ric=calc_ic(pred,label)
assert len(ic)==len(ric)==871
metrics={'IC':repr(float(ic.mean())),'ICIR':repr(float(ic.mean()/ic.std())),'Rank IC':repr(float(ric.mean())),'Rank ICIR':repr(float(ric.mean()/ric.std()))}
pred.to_frame().to_pickle('pred.pkl');ic.to_pickle('ic.pkl');ric.to_pickle('ric.pkl')
delta=pred.astype(float)-orig.astype(float)
result=dict(candidate='MSPEC16Weights-NativeProduction',checkpoint_recorder=art.parent.name,fingerprint=finger,checkpoint_sha=sha((art/'params.pkl').read_bytes()),index_sha=sha(pd.util.hash_pandas_object(ix).values.tobytes()),samples=len(pred),days=len(ic),metrics=metrics,calls=dict(calls),predict_seconds=predict_seconds,total_seconds=time.perf_counter()-wall_started,peak_bytes=torch.npu.max_memory_allocated(),prediction_changed=int(delta.ne(0).sum()),prediction_mae=float(delta.abs().mean()),prediction_rms=float(np.sqrt((delta**2).mean())),prediction_max=float(delta.abs().max()),scope='one fixed-weight native inference, no training or backtest; not independent end-to-end acceptance')
Path('result.json').write_text(json.dumps(result,indent=2))
print('RESULT',json.dumps(result),flush=True)
