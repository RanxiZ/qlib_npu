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
art,=(base/'run01/mlruns').glob('*/714afbe7de554ffa930f201d502d7a01/artifacts')
cfg=YAML(typ='safe',pure=True).load((base/'seeded.yaml').read_text())
qlib.init(**cfg['qlib_init'])
sha=lambda b: hashlib.sha256(b).hexdigest()
model=pd.read_pickle(art/'params.pkl')
net=model.ALSTM_model.to(model.device).eval()
assert net.rnn.num_layers==2 and model.pred_batch_size==16000 and not model.use_fp16 and not torch.npu.matmul.allow_hf32
test=init_instance_by_config(cfg['task']['dataset']).prepare('test',col_set=['feature','label'],data_key='infer')
test.config(fillna_type='ffill+bfill')
ix=test.get_index()
orig=pd.read_pickle(art/'pred.pkl').iloc[:,0]
label=pd.read_pickle(art/'label.pkl').iloc[:,0]
assert ix.equals(orig.index) and ix.is_unique and len(ix)==261207
data=to_infer_device(test.to_numpy()[:,:,:-1],model.device,use_fp16=False,cache=InferTensorCache())
pf=art/'portfolio_analysis'
def paths(pos,obj):
    holdings={str(d):sorted((str(k),float(v.get_stock_amount(k))) for k in v.get_stock_list()) for d,v in pos.items()}
    def orders(fields):
        return {str(d):pd.DataFrame({k:pd.Series(np.asarray(v.data[k].data),index=v.data[k].index.tolist()) for k in fields}).sort_index().to_json(double_precision=15) for d,v in obj.order_indicator_his.items()}
    return [holdings,orders(['amount','trade_dir']),orders(['deal_amount','trade_dir','trade_price'])]
oldpaths=paths(pd.read_pickle(pf/'positions_normal_1day.pkl'),pd.read_pickle(pf/'indicators_normal_1day_obj.pkl'))
with torch.no_grad():
    for start in (0,256000):
        assert np.array_equal(net(data[start:start+16000]).cpu().numpy().ravel(),orig.values[start:start+16000])
native_layer=npu_rnn.gru_layer_forward
def hf_layer(*args):
    torch.npu.matmul.allow_hf32=True
    try:
        return native_layer(*args)
    finally:
        torch.npu.matmul.allow_hf32=False
for arm,size in [('B',800),('C',16000)]:
    output=Path(arm+'.json')
    if output.exists(): continue
    npu_rnn.gru_layer_forward=hf_layer if arm=='C' else native_layer
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    start=time.perf_counter()
    with torch.no_grad():
        pred=pd.Series(torch.cat([net(data[i:i+size]) for i in range(0,len(ix),size)]).cpu().numpy().ravel(),index=ix,name='score')
    elapsed=time.perf_counter()-start
    peak=torch.npu.max_memory_allocated()
    assert np.isfinite(pred).all() and not torch.npu.matmul.allow_hf32
    diff=pred.astype(float)-orig
    daystats=[]
    for day,v in pred.groupby(level='datetime'):
        old=orig.loc[v.index]
        top=lambda s:set(s.sort_values(ascending=False,kind='stable').head(50).index)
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
    changes=[[d for d in sorted(set(a)|set(b)) if a.get(d)!=b.get(d)] for a,b in zip(oldpaths,paths(pos,obj))]
    output.write_text(json.dumps(dict(metrics={k:repr(float(v)) for k,v in vals.items()},checkpoint=sha((art/'params.pkl').read_bytes()),index=sha(pd.util.hash_pandas_object(ix).values.tobytes()),tail=len(ix)%size,rows=len(ix),days=daystats,paths=changes,seconds=elapsed,backtest=bt,peak=peak,max_abs=diff.abs().max(),mae=diff.abs().mean(),rms=np.sqrt((diff**2).mean()))))
