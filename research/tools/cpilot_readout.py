"""Single predeclared device candidate. Execute full replay only after three validation screens."""
from pathlib import Path
import time,statistics,copy
import numpy as np,pandas as pd
setup=Path('../valid_path/panel.py').read_text().split('records=[]')[0]
exec(compile(setup,'valid_setup','exec'))
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis,indicator_analysis
from qlib.backtest import backtest
from qlib.contrib.model.pytorch_alstm_ts import to_infer_device
layer=net.fc_out
native=layer.forward
def reduction(x):
    assert x.device.type=='npu' and x.dtype==layer.weight.dtype==torch.float32
    return (x*layer.weight).sum(-1,keepdim=True)+layer.bias
def bench(x,fn):
    layer.forward=fn
    net(x);torch.npu.synchronize();times=[]
    for _ in range(5):
        start=time.perf_counter();net(x);torch.npu.synchronize();times.append(time.perf_counter()-start)
    return statistics.median(times)
rows=[]
with torch.no_grad():
    if Path('screen.json').exists():
        rows=json.loads(Path('screen.json').read_text())['rows']
    else:
        for day in (sessions[0],sessions[len(sessions)//2],sessions[-1]):
            sel=np.flatnonzero(dates==day);n=len(sel);ids=np.r_[sel,np.flatnonzero(dates!=day)[:model.pred_batch_size-n]]
            x=torch.tensor(v[ids][:,:,:-1].copy()).float();xd=x.to('npu');o=ref(x[:n].double())
            order=torch.argsort(o)
            def errors(q):
                e=cpu(q[:n])-o
                return [float(e.square().mean().sqrt()),float(e[order].diff().square().mean().sqrt())]
            layer.forward=native;before=errors(net(xd));layer.forward=reduction;after=errors(net(xd))
            t=[bench(xd,fn) for fn in (native,reduction)]
            rows.append(dict(day=str(day.date()),before=before,after=after,warm=t))
        trace_x=torch.ones((model.pred_batch_size,128),device='npu')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            reduction(trace_x);torch.npu.synchronize()
        events=sorted({e.key for e in prof.key_averages() if any(k in e.key.lower() for k in ['mul','sum','reduce','add'])})
        screen=dict(rows=rows,events=events)
        print('SCREEN',json.dumps(screen),flush=True)
        Path('screen.json').write_text(json.dumps(screen))
    if not all(all(a<b for a,b in zip(r['after'],r['before'])) for r in rows) or 17*max(r['warm'][1]-r['warm'][0] for r in rows)>34.834:
        print('STOP validation or cost');raise SystemExit(0)
    art=ck.parent;test=ds.prepare('test',col_set=['feature','label'],data_key='infer');test.config(fillna_type='ffill+bfill')
    ix=test.get_index();prod=pd.read_pickle(art/'pred.pkl').iloc[:,0].reindex(ix);oracle=pd.read_pickle(root/'fp64/pred64.pkl').iloc[:,0].reindex(ix)
    label=pd.read_pickle(art/'label.pkl').iloc[:,0].reindex(ix);assert len(ix)==261207 and ix.is_unique and prod.notna().all() and oracle.notna().all()
    features=test.to_numpy()[:,:,:-1];data=to_infer_device(features,next(net.parameters()).device,use_fp16=model.use_fp16,cache=mod.InferTensorCache())
    layer.forward=native
    for pos in [0,(len(ix)-1)//model.pred_batch_size*model.pred_batch_size]:
        assert np.array_equal(net(data[pos:pos+model.pred_batch_size]).cpu().numpy().flatten(),prod.iloc[pos:pos+model.pred_batch_size].values)
    layer.forward=reduction;torch.npu.synchronize();start=time.perf_counter()
    pred=pd.Series(torch.cat([net(data[i:i+model.pred_batch_size]) for i in range(0,len(ix),model.pred_batch_size)]).cpu().numpy().reshape(-1),index=ix,name='score').to_frame()
    seconds=time.perf_counter()-start;assert pred.score.dtype==np.float32 and np.isfinite(pred.score).all();pred.to_pickle('pred.pkl')
    ic,ric=calc_ic(pred.score,label);base=pd.read_pickle(root/'fp64/daily.pkl').sort_index();ric=ric.sort_index()
    assert ric.index.equals(base.index)
    change={k:int((ric!=v).sum()) for k,v in base.items()}
    raw={k:float(np.sqrt(np.mean((x.astype(float)-oracle)**2))) for k,x in [('native',prod),('candidate',pred.score)]}
src=(root/'fp64/replay.py').read_text();sha=lambda b:hashlib.sha256(b).hexdigest()
exec(src[src.index('def business'):src.index('cfg=YAML')])
exec(src[src.index('pc=copy.deepcopy'):src.index("print('FP64_STATS'")])
out=dict(metrics={k:repr(float(v)) for k,v in vals.items()},rank_sd=float(ric.std()),ric_days=change,pred_seconds=seconds,backtest_and_summary_s=time.monotonic()-start,raw_rms=raw,business=business(pos,obj))
Path('result.json').write_text(json.dumps(out));print('RESULT',json.dumps(out),flush=True)
