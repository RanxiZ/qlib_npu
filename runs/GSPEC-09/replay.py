"""N01 fixed checkpoint; allow device HF32 only inside the GRU body."""
from pathlib import Path
from collections import Counter
import copy, hashlib, json, time
import numpy as np
import pandas as pd
import torch, torch_npu, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model.infer_utils import InferTensorCache
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.eva.alpha import calc_ic
from qlib.backtest import backtest

root=Path('/workspace/gru_alignment')
cfgdir=root/'GRU-N01_qf3bn2t1'
art,=(root/'mixed_formal_cebSDd').glob('mlruns/*/6d50014fe0b54733ba199def1126b8f5/artifacts')
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(cfgdir/'npu.yaml')=='26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
cfg=YAML(typ='safe').load(cfgdir/'npu.yaml')
qlib.init(**cfg['qlib_init'])
ds=init_instance_by_config(cfg['task']['dataset'])
model=pd.read_pickle(art/'params.pkl')
model.device=torch.device('npu:0')
net=model.GRU_model.to(model.device).eval()
model._infer_cache=InferTensorCache()
import inspect
from qlib.contrib.model import npu_rnn as cells
native=cells.gru_layer_forward
assert sha(Path(inspect.getfile(native)))=='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
assert sha(Path(inspect.getfile(type(model))))=='c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594'
assert not torch.npu.matmul.allow_hf32 and not model.use_fp16 and model.pred_batch_size==16000
from types import FunctionType, SimpleNamespace
coverage=[]
permits=set()
def project(x,weight,bias):
    permit=weight.shape[1]==64
    torch.npu.matmul.allow_hf32=permit
    permits.add((tuple(x.shape),permit))
    return torch.nn.functional.linear(x,weight,bias)
mixed=FunctionType(native.__code__,dict(native.__globals__,F=SimpleNamespace(linear=project)))
def scoped(*args):
    assert not torch.npu.matmul.allow_hf32
    coverage.append(len(args[0]))
    try:
        return mixed(*args)
    finally:
        torch.npu.matmul.allow_hf32=False
def stats(z):
    z=np.asarray(z,dtype=np.float64)
    return dict(rms=float(np.sqrt(np.mean(z*z))),mae=float(np.mean(abs(z))),max=float(np.max(abs(z))))
def emit(k,o): print(k,json.dumps(o,allow_nan=False),flush=True)
cells.gru_layer_forward=scoped
assert sha(art/'params.pkl')=='635ed980cff1d4d61604d64463eddabd8c016bbbbc7dcb2efa55975120c5110e'
def params():
    return {k:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,t in net.named_parameters()}
before=params()
model.pred_batch_size=800
prepare_start=time.monotonic()
emit('identity',dict(recorder=art.parent.name,checkpoint=sha(art/'params.pkl'),params={k:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,t in net.named_parameters()}))
test=ds.prepare('test',col_set=['feature','label'],data_key='infer')
test.config(fillna_type='ffill+bfill')
digest=hashlib.sha256()
for i in range(0,len(test),1024):
    block=np.ascontiguousarray(test[np.arange(i,min(i+1024,len(test)))],dtype='<f8')
    block[np.isnan(block)]=np.nan
    digest.update(block.tobytes())
assert digest.hexdigest()=='41dbd1fcffd7df5229ace1afc73669d1243e89941b50fe98545eb28ecc2536fb'
emit('data_preparation_seconds',time.monotonic()-prepare_start)
a=pd.read_pickle(art/'pred.pkl').iloc[:,0]
label=pd.read_pickle(art/'label.pkl').iloc[:,0]
torch.npu.synchronize()
torch.npu.reset_peak_memory_stats()
t=time.monotonic()
b=model.predict(ds)
torch.npu.synchronize()
assert coverage==[800]*652+[407]*2 and not torch.npu.matmul.allow_hf32
assert b.index.equals(test.get_index())
assert b.index.equals(a.index) and len(b)==261207 and b.dtype==np.float32 and np.isfinite(b).all()
prediction_seconds=time.monotonic()-t
assert params()==before
emit('coverage',dict(batches=327,tail=407,permits=sorted(permits)))
if np.array_equal(b.values,a.values):
    emit('identical',dict(value=True,prediction_seconds=prediction_seconds,peak_bytes=torch.npu.max_memory_allocated()))
    raise SystemExit(0)
save_start=time.monotonic()
b.to_pickle('pred.pkl')
emit('save_seconds',time.monotonic()-save_start)
emit('pred',dict(seconds=prediction_seconds,peak_bytes=torch.npu.max_memory_allocated(),B_A=stats(b.astype(float)-a)))
ic,ric=calc_ic(b,label); ia,ra=calc_ic(a,label)
ranka=a.groupby(level='datetime').rank();rankb=b.groupby(level='datetime').rank()
def top(s):return s.sort_index().groupby(level='datetime').rank(method='first',ascending=False)<=50
daily=pd.DataFrame(dict(ic=ic,ric=ric,ic_A=ia,ric_A=ra,rank_changed=(ranka!=rankb).groupby(level='datetime').sum(),top_changed=(top(a)!=top(b)).groupby(level='datetime').any()))
assert len(daily)==871
daily.to_pickle('daily.pkl')
emit('days',dict(rank_days=int((daily.rank_changed>0).sum()),rank_rows=int(daily.rank_changed.sum()),top50=int(daily.top_changed.sum()),ic_days=int((ic!=ia).sum()),ric_days=int((ric!=ra).sum()),ic_delta=stats(ic-ia),ric_delta=stats(ric-ra)))
pc=copy.deepcopy(cfg['port_analysis_config']);pc['strategy']['kwargs']['signal']=b.to_frame('score')
executor=pc.get('executor',dict(classname='')).copy()
if not pc.get('executor'):executor={'class':'SimulatorExecutor','module_path':'qlib.backtest.executor','kwargs':dict(time_per_step='day',generate_portfolio_metrics=True)}
t=time.monotonic();port,ind=backtest(executor=executor,strategy=pc['strategy'],**pc['backtest']);bt=time.monotonic()-t
report,pos=port['1day'];assert len(report)==871;indic=ind['1day'][1]
pd.to_pickle((report,pos,indic),'business.pkl')
folder=art/'portfolio_analysis'
oldpos=pd.read_pickle(folder/'positions_normal_1day.pkl')
oldind=pd.read_pickle(folder/'indicators_normal_1day_obj.pkl')
oldreport=pd.read_pickle(folder/'report_normal_1day.pkl')
def fields(obj,keys):
    return {d:pd.DataFrame({k:pd.Series(r.data[k].data,index=r.data[k].index.tolist()) for k in keys}).sort_index() for d,r in obj.order_indicator_his.items()}
def diff(x,y,eq):
    assert set(x)==set(y)
    changed=[str(d) for d in sorted(x) if not eq(x[d],y[d])]
    return [len(changed),next(iter(changed),None)]
business={'backtest_s':bt,'holdings':diff(pos,oldpos,lambda x,y:set(x.get_stock_list())==set(y.get_stock_list()))}
for key,fs in [('orders',['amount','trade_dir']),('fills',['deal_amount','trade_dir','trade_price'])]:
    business[key]=diff(fields(indic,fs),fields(oldind,fs),lambda x,y:x.equals(y))
for k in ['return','cost']:business[k+'_delta']=stats(report[k]-oldreport[k])
emit('business',business)
m={'IC':ic.mean(),'ICIR':ic.mean()/ic.std(),'Rank IC':ric.mean(),'Rank ICIR':ric.mean()/ric.std()}
for c,z in [('without',report['return']-report['bench']),('with',report['return']-report['bench']-report['cost'])]:
    m.update({f'1day.excess_return_{c}_cost.{k}':v for k,v in risk_analysis(z,freq='1day')['risk'].items()})
emit('metrics',{k:str(float(v)) for k,v in m.items()})
