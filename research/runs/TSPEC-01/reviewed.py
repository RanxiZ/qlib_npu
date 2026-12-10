"""CPU diagnostic adapted from GRU rank02b, using ALSTM's own full forward."""
import base64,copy,hashlib,io,json,os,pickle,sys,time,zlib
from pathlib import Path
import numpy as np,pandas as pd,torch,qlib
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis,indicator_analysis
from qlib.backtest import backtest
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
old=Path('/home/h60072769/alstm_phase2_evidence/native_seed_20261123')
rid='6a6385578a6b46b69c3ddfed80dcbd58'
art,=old.glob('**/'+rid+'/artifacts')
out=Path.cwd()
assert hashlib.sha256((art/'params.pkl').read_bytes()).hexdigest()=='81d7550dc78ad0aaf6375af23596aa508e9609262992cd04c7c785bff5bc6a67'
assert hashlib.sha256((old/'seeded.yaml').read_bytes()).hexdigest()=='e9acbd1e3b9e9061df13b9e90ce51ce456adaaed1a973dd42945a849c8060bb4'
sha=lambda b:hashlib.sha256(b).hexdigest()
def business(pos,indicator):
    holdings=[]; orders=[]; fills=[]
    for day,p in sorted(pos.items()):
        holdings.append([str(day),[(str(k),float(p.get_stock_amount(k))) for k in sorted(p.get_stock_list())]])
    for day,r in sorted(indicator.order_indicator_his.items()):
        def frame(fields):
            v={k:pd.Series(np.asarray(r.data[k].data),index=r.data[k].index.tolist()) for k in fields}
            f=pd.DataFrame(v).sort_index(); assert f.index.is_unique
            return [str(day),[str(i) for i in f.index],f.astype(float).values.tolist()]
        orders.append(frame(['amount','trade_dir'])); fills.append(frame(['deal_amount','trade_dir','trade_price']))
    return [sha(json.dumps(v,separators=(',',':')).encode()) for v in (holdings,orders,fills)]
cfg=YAML(typ='safe',pure=True).load((old/'seeded.yaml').read_text()); pf=art/'portfolio_analysis'
original=pd.read_pickle(art/'pred.pkl').iloc[:,0]; label=pd.read_pickle(art/'label.pkl').iloc[:,0]; ric0=pd.read_pickle(art/'sig_analysis/ric.pkl')
print('RECORDER',rid,flush=True)
print('PRODUCTION_BUSINESS',business(pd.read_pickle(pf/'positions_normal_1day.pkl'),pd.read_pickle(pf/'indicators_normal_1day_obj.pkl')),flush=True)
class CPUReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            return lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(module,name)
torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
with (art/'params.pkl').open('rb') as f: net=CPUReader(f).load().ALSTM_model.cpu().double().eval()
import inspect
assert sha(Path(inspect.getfile(type(net))).read_bytes())=='74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362'
qlib.init(**cfg['qlib_init']); ds=init_instance_by_config(cfg['task']['dataset']); view=ds.prepare('test',col_set=['feature','label'],data_key='infer');view.config(fillna_type='ffill+bfill')
idx=view.get_index()
arrays=(view.data_arr,view.idx_arr,view.idx_map,pd.util.hash_pandas_object(idx).values)
assert [sha(np.ascontiguousarray(x).view('u1')) for x in arrays]==['d6ca3e837bb80b0e0a73277d5c051159d49d24058afed226741afaf3a54e4bf4', 'ba08d41c2faff196c1f833213a33f7a990aeeb3883ef67e5bd8ab5c0b7d9c1c0', '32d34abbdf667375e817135b40e4e516428de4043d95a264312d685ca4f18ec4', '6df9e09f9480278ee0844442b7502a6667690d29f088f5859b3962ab2fcbd8ec']
for v in (original,label):
    assert idx.is_unique and v.index.is_unique and len(idx)==len(v)==261207 and idx.isin(v.index).all()
original=original.reindex(idx); label=label.reindex(idx)
@torch.no_grad()
def forward(ids):
    x=np.ascontiguousarray(view[ids][:,:,:-1],dtype=np.float32); return net(torch.from_numpy(x).double()).reshape(-1).numpy()
ids=np.linspace(0,len(idx)-1,512,dtype=int);forward(ids); start=time.monotonic(); full=forward(ids); estimate=(time.monotonic()-start)*np.ceil(len(idx)/512)
split=np.r_[forward(ids[:173]),forward(ids[173:])]; print('FP64_PANEL',estimate,float(np.max(np.abs(full-split))),float(np.max(np.abs(full-original.iloc[ids].values))),flush=True)
assert estimate<600 and pd.Series(full).rank().equals(pd.Series(split).rank())
start=time.monotonic(); chunks=[]
for j in range(0,len(idx),512):
    chunks.append(forward(np.arange(j,min(j+512,len(idx))))); assert time.monotonic()-start<600
pred=pd.DataFrame({'score':np.concatenate(chunks)},index=idx);assert np.isfinite(pred.values).all(); pred.to_pickle(out/'pred64.pkl')
ic,ric=calc_ic(pred.score,label); pd.DataFrame({'production':ric0,'fp64':ric}).to_pickle(out/'daily.pkl')
# Only the sparse per-platform differences need returning in addition to production.
delta=[(i,float(y)) for i,(x,y) in enumerate(zip(ric0.sort_index(),ric.sort_index())) if x!=y];assert len(ric)==871
pc=copy.deepcopy(cfg['port_analysis_config']);pc['strategy']['kwargs']['signal']=pred
ex=pc.get('executor',{'class':'SimulatorExecutor','module_path':'qlib.backtest.executor','kwargs':{'time_per_step':'day','generate_portfolio_metrics':True}})
port,ind=backtest(executor=ex,strategy=pc['strategy'],**pc['backtest']); report,pos=port['1day']; indicators,obj=ind['1day']
print('FP64_BUSINESS',business(pos,obj)); vals={'IC':ic.mean(),'Rank IC':ric.mean(),'ICIR':ic.mean()/ic.std(),'Rank ICIR':ric.mean()/ric.std()}
for tag,r in [('benchmark',report.bench),('excess_return_without_cost',report['return']-report.bench),('excess_return_with_cost',report['return']-report.bench-report.cost)]:
    vals.update({'1day.'+tag+'.'+k:v for k,v in risk_analysis(r,freq='1day').risk.items()})
vals.update({'1day.'+k:v for k,v in indicator_analysis(indicators).value.items()});assert len(vals)==22
assert all(np.isfinite(v) for v in vals.values())
print('FP64_METRICS',json.dumps({k:repr(float(v)) for k,v in vals.items()}),flush=True)
