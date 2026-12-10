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

from projection import round_operand, gru_layer_forward
import torch.nn.functional as F
assert not torch.npu.matmul.allow_hf32
for k in [20,64]:
    for side in ['left','right']:
        a=torch.zeros(256,k); b=torch.zeros(192,k)
        vals=torch.tensor([1+i/2048 for i in [1,3,5]]+[-1-i/2048 for i in [1,3,5]])
        a[:,0]=1; b[:,0]=1
        (a if side=='left' else b)[:6,0]=vals
        aa,bb=a.npu(),b.npu()
        for op in [lambda l,r:l@r.T, F.linear]:
            y=op(aa,bb).cpu()
            assert torch.equal((y[:6,0] if side=='left' else y[0,:6]),vals)
            y=op(round_operand(aa),round_operand(bb)).cpu()
            assert (y[:6,0] if side=='left' else y[0,:6]).tolist()==[1,1.001953125,1.001953125,-1,-1.001953125,-1.001953125]
bits=np.array([0,0x80000000,1,4097,0x3fffffff,0x7f7fffff,0xff800000,0x7fc12345],dtype=np.uint32)
out=round_operand(torch.from_numpy(bits.view(np.float32)).npu()).cpu().numpy().view(np.uint32)
assert out.tolist()==[0,0x80000000,0,8192,0x40000000,0x7f800000,0xff800000,0x7fc12345],out
print('preflight PASS',flush=True)

root=Path('/workspace/gru_alignment')
cfgdir=root/'GRU-N01_qf3bn2t1'
art,=cfgdir.glob('run_01/mlruns/*/efc23df0f2c44c52866d59c4c1f509c9/artifacts')
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(art/'params.pkl')=='e1ad4c72163fa6be55c6c7495ffe3591568e8739edafc662247a7603eb865ba8'
cfg=YAML(typ='safe').load(cfgdir/'npu.yaml')
qlib.init(**cfg['qlib_init'])
ds=init_instance_by_config(cfg['task']['dataset'])
model=pd.read_pickle(art/'params.pkl')
model.device=torch.device('npu:0')
net=model.GRU_model.to(model.device).eval()
cpu=copy.deepcopy(net).cpu().double()
h=hashlib.sha256()
for k,t in cpu.state_dict().items(): h.update(k.encode()+bytes(1)+t.detach().contiguous().numpy().tobytes())
assert h.hexdigest()=='b2033a3d886de12ffb6df1ff8d5a7917833ffbb95ca7b2e34b405c1346d6821b'
model._infer_cache=InferTensorCache()
v=ds.prepare('valid',col_set=['feature','label'],data_key='infer')
v.config(fillna_type='ffill+bfill')
idx=v.get_index();dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
ids=[i for j in np.linspace(0,len(days)-1,8,dtype=int) for i in sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32]]
x=torch.from_numpy(np.ascontiguousarray(v[np.array(ids)][:,:,:-1]))
assert hashlib.sha256(x.numpy().tobytes()).hexdigest()=='713724cb84eb1328034c2314f73007e2dd5ccbf60428b1f7cebb4f0f5be6da3f'
torch.set_num_threads(1)
with torch.no_grad(): ref=cpu(x.double()).numpy()
x=x.npu()
namespace=type(net).forward.__globals__; body=namespace['rnn_forward']
def scoped(*args):
    assert not torch.npu.matmul.allow_hf32
    try:
        torch.npu.matmul.allow_hf32=True
        return body(*args)
    finally: torch.npu.matmul.allow_hf32=False
def stats(z):
    z=np.asarray(z,dtype=np.float64)
    return dict(rms=float(np.sqrt(np.mean(z*z))),mae=float(np.mean(abs(z))),max=float(np.max(abs(z))))
def emit(k,o):print(k,json.dumps(o,allow_nan=False),flush=True)
assert not torch.npu.matmul.allow_hf32 and not model.use_fp16
with torch.no_grad():
    for tag,f in [('A',body),('B',scoped),('C',body)]:
        if tag=='C': body.__globals__['gru_layer_forward']=gru_layer_forward
        namespace['rnn_forward']=f
        for _ in range(3):net(x)
        torch.npu.synchronize();t=time.monotonic()
        for _ in range(10):p=net(x)
        torch.npu.synchronize();dt=(time.monotonic()-t)/10
        assert p.dtype==torch.float32 and p.device.type=='npu' and torch.isfinite(p).all()
        np.save('panel_'+tag+'.npy',p.cpu().numpy()); emit('panel',dict(peak_bytes=torch.npu.max_memory_allocated(),mode=tag,seconds=dt,vs_fp64=stats(p.cpu().numpy()-ref)))
a=pd.read_pickle(art/'pred.pkl').iloc[:,0]
label=pd.read_pickle(art/'label.pkl').iloc[:,0]
fp=pd.read_pickle(root/'rank02b/pred64.pkl').iloc[:,0]
assert fp.dtype==np.float64 and fp.index.equals(a.index)
torch.npu.synchronize();t=time.monotonic()
b=model.predict(ds);torch.npu.synchronize();dt=time.monotonic()-t
assert b.index.equals(a.index) and len(b)==261207 and b.dtype==np.float32 and np.isfinite(b).all()
b.to_pickle('pred.pkl')
emit('pred',dict(seconds=dt,B_A=stats(b.astype(float)-a),A_REF=stats(a-fp),B_REF=stats(b-fp)))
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
report,pos=port['1day'];indic=ind['1day'][1]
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
prof=torch_npu.profiler
with torch.no_grad(),prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU]) as trace:
    net(x);torch.npu.synchronize()
trace.export_chrome_trace('trace.json')
e=json.loads(Path('trace.json').read_text());e=e if isinstance(e,list) else e['traceEvents']
pids={z.get('pid') for z in e if z.get('name')=='process_name' and any(a in str(z.get('args')).lower() for a in ['ascend','hardware'])}
kern=Counter(z['name'] for z in e if z.get('pid') in pids and z.get('ph')=='X')
emit('trace',dict(total=sum(kern.values()),kernels=kern.most_common(25)))
