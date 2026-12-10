"""Run on the NPU host with the archived production recorder."""
import copy, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch_npu, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model import npu_rnn
from qlib.contrib.model.pytorch_alstm_ts import to_infer_device, InferTensorCache
from qlib.backtest import backtest
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis, indicator_analysis

base=Path('/workspace/alstm_B_five_20261125')
art,=Path('/workspace/alstm_phase2/MSPEC07_full/mlruns').glob('*/d30f002d168c499494bbe4732576049c/artifacts')
cfg=YAML(typ='safe',pure=True).load((base/'seeded.yaml').read_text())
qlib.init(**cfg['qlib_init'])
sha=lambda b: hashlib.sha256(b).hexdigest()
assert sha((art/'params.pkl').read_bytes())=='12212cad928c445f488f9ae98c5b247f9e214167d86ee0ba22e9918010b0fea8'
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
assert finger=='b1ce54368073b6ebdade39b6095a982a137595660d54d39beb5416586429af0d'
assert sha(pd.util.hash_pandas_object(ix).values.tobytes())=='6df9e09f9480278ee0844442b7502a6667690d29f088f5859b3962ab2fcbd8ec'
assert model.seed==20261123 and isinstance(net.rnn,torch.nn.GRU) and net.rnn.hidden_size==64

assert not net.training and len(ix)%16000==5207
data=to_infer_device(test.to_numpy()[:,:,:-1],model.device,use_fp16=False,cache=InferTensorCache())
pf=art/'portfolio_analysis'
def paths(pos,obj):
    holdings={str(d):sorted((str(k),float(v.get_stock_amount(k))) for k in v.get_stock_list()) for d,v in pos.items()}
    def orders(fields):
        return {str(d):pd.DataFrame({k:pd.Series(np.asarray(v.data[k].data),index=v.data[k].index.tolist()) for k in fields}).sort_index() for d,v in obj.order_indicator_his.items()}
    return [holdings,orders(['amount','trade_dir']),orders(['deal_amount','trade_dir','trade_price'])]
oldpaths=paths(pd.read_pickle(pf/'positions_normal_1day.pkl'),pd.read_pickle(pf/'indicators_normal_1day_obj.pkl'))
from first_layer import input_projection_only
with input_projection_only(npu_rnn,net.rnn,torch.npu.matmul), torch.no_grad():
    for start in (0,256000):
        assert np.array_equal(net(data[start:start+16000]).cpu().numpy().ravel(),orig.values[start:start+16000])
from collections import Counter
from torch.nn import functional as F
flags=torch.npu.matmul
linear=F.linear
names={id(getattr(net.rnn,f'weight_{k}_l{i}')):f'L{i}.{k}' for i in range(2) for k in ('ih','hh')}
counts=Counter()
def observed(x,w,b=None):
    name=names.get(id(w),'other')
    assert bool(flags.allow_hf32)==(name in ('L0.ih','L1.ih')),name
    counts[name]+=1
    return linear(x,w,b)
size=16000
output=Path('result.json')
Path('candidate.started').touch(exist_ok=False)
F.linear=observed
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
native=npu_rnn.gru_layer_forward
@contextmanager
def both_inputs():
    original_linear=linear
    def project(x,w,b):
        if x.ndim==3:
            try:
                flags.allow_hf32=True
                return F.linear(x,w,b)
            finally:flags.allow_hf32=False
        return F.linear(x,w,b)
    npu_rnn.gru_layer_forward=FunctionType(native.__code__,dict(native.__globals__,F=SimpleNamespace(linear=project)))
    try:yield
    finally:npu_rnn.gru_layer_forward=native;flags.allow_hf32=False
try:
    with both_inputs():
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start=time.perf_counter()
        with torch.no_grad():
            pred=pd.Series(torch.cat([net(data[i:i+size]) for i in range(0,len(ix),size)]).cpu().numpy().ravel(),index=ix,name='score')
        elapsed=time.perf_counter()-start
        peak=torch.npu.max_memory_allocated()
finally:
    F.linear=linear
assert counts=={'L0.ih':17,'L0.hh':340,'L1.ih':17,'L1.hh':340,'other':68},counts
assert fingerprint()==finger
assert np.isfinite(pred).all() and not torch.npu.matmul.allow_hf32
diff=pred.astype(float)-orig
if np.array_equal(pred.values,orig.values):
    output.write_text(json.dumps(dict(identical=True,seconds=elapsed,peak=peak,fingerprint=finger,counts=dict(counts),rows=len(pred))))
    print('IDENTICAL_SKIP_BACKTEST',flush=True)
    raise SystemExit(0)
daystats=[]
for day,v in pred.groupby(level='datetime'):
    old=orig.loc[v.index]
    top=lambda s:set(s.sort_index().sort_values(ascending=False,kind='stable').head(50).index)
    daystats.append([str(day),int((v.rank()!=old.rank()).sum()),len(top(v)-top(old))])
ic,ric=calc_ic(pred,label)
vals={'IC':ic.mean(),'ICIR':ic.mean()/ic.std(),'Rank IC':ric.mean(),'Rank ICIR':ric.mean()/ric.std()}
pc=copy.deepcopy(cfg['port_analysis_config'])
pc['strategy']['kwargs']['signal']=pred.to_frame()
ex=pc.get('executor',{'class':'SimulatorExecutor','module_path':'qlib.backtest.executor','kwargs':{'time_per_step':'day','generate_portfolio_metrics':True}})
start=time.perf_counter()
port,ind=backtest(executor=ex,strategy=pc['strategy'],**pc['backtest'])
bt=time.perf_counter()-start
r,pos=port['1day']; indic,obj=ind['1day']
assert len(r)==len(daystats)==871
for tag,x in [('benchmark',r.bench),('excess_return_without_cost',r['return']-r.bench),('excess_return_with_cost',r['return']-r.bench-r.cost)]:
    vals.update({'1day.'+tag+'.'+k:n for k,n in risk_analysis(x,freq='1day').risk.items()})
vals.update({'1day.'+k:n for k,n in indicator_analysis(indic).value.items()})
newpaths=paths(pos,obj)
def changed(left,right,equal):
    assert left.keys()==right.keys() and len(left)==871
    return [d for d in sorted(left) if not equal(left[d],right[d])]
changes=dict(holding_records=changed(oldpaths[0],newpaths[0],lambda a,b:a==b),
             holding_members=changed(oldpaths[0],newpaths[0],lambda a,b:[k for k,v in a]==[k for k,v in b]),
             orders=changed(oldpaths[1],newpaths[1],lambda a,b:a.equals(b)),
             fills=changed(oldpaths[2],newpaths[2],lambda a,b:a.equals(b)))
di,dri=calc_ic(orig,label)
daily=pd.concat([di,dri,ic,ric],axis=1,keys=['D_IC','D_RankIC','C_IC','C_RankIC'])
assert len(daily)==871
pred.to_pickle('candidate_pred.pkl');pd.to_pickle((r,pos,indic,obj),'candidate_business.pkl')
output.write_text(json.dumps(dict(metrics={k:repr(float(v)) for k,v in vals.items()},fingerprint=finger,
    checkpoint=sha((art/'params.pkl').read_bytes()),index=sha(pd.util.hash_pandas_object(ix).values.tobytes()),
    tail=len(ix)%size,rows=len(ix),days=daystats,daily=json.loads(daily.to_json(orient='split',date_format='iso',double_precision=15)),
    paths=changes,seconds=elapsed,backtest=bt,peak=peak,counts=dict(counts),max_abs=diff.abs().max(),mae=diff.abs().mean(),rms=np.sqrt((diff**2).mean()))))
