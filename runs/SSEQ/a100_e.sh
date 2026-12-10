(
set -euo pipefail
echo GRU_SSEQ04_BEGIN
trap 'echo "GRU_SSEQ04_END status=$?"' EXIT
cd /home/h60072769/qlib/examples
export CUDA_VISIBLE_DEVICES=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c PYTHONHASHSEED=20261123
test "$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
out=$(mktemp -d /tmp/gru_sseq04.XXXXXX)
echo "A100_local=$out"
python3 -u - "$out" >"$out/run.log" 2>&1 <<'PY' || { tail -15 "$out/run.log"; exit 1; }
import sys, json, pickle, hashlib, inspect, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, qlib
from torch.nn.functional import linear
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.backtest import backtest
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.eva.alpha import calc_ic
O=Path(sys.argv[1]); R=Path('/tmp/gru_a100_five_135o7yej'); T=Path('/tmp/gru_protocol__0yudcpv')
P,=R.glob('run_1/mlruns/*/b4d9ae54eb4143b99a5f6449f3f05260/artifacts'); F=P/'portfolio_analysis'
def sha(b): return hashlib.sha256(b).hexdigest()
def emit(k,v): print('RESULT',k,json.dumps(v,default=str,allow_nan=False))
assert sha((R/'seeded.yaml').read_bytes())=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
cfg=YAML(typ='safe').load(R/'seeded.yaml'); qlib.init(**cfg['qlib_init']); ds=init_instance_by_config(cfg['task']['dataset'])
m=pd.read_pickle(P/'params.pkl'); m.device=torch.device('cuda:0'); net=m.GRU_model.to(m.device).eval()
assert sha(Path(inspect.getfile(type(m))).read_bytes())=='d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c'
finger={k:sha(p.detach().cpu().contiguous().numpy().tobytes()) for k,p in net.named_parameters()}
assert sha(json.dumps(finger,sort_keys=True).encode())=='ca286d2fd8553af339837fd73359acf5336c1a035923857ceb625dac79d921cf'
assert 'A100' in torch.cuda.get_device_name() and torch.backends.cudnn.enabled and torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32
emit('environment',[torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,torch.backends.cudnn.version(),True,True])
A=pd.read_pickle(P/'pred.pkl').iloc[:,0]; Y=pd.read_pickle(P/'label.pkl').iloc[:,0]
view=ds.prepare('test',col_set=['feature','label'],data_key='infer'); view.config(fillna_type='ffill+bfill')
assert len(A)==len(Y)==261207 and A.index.is_unique and Y.index.is_unique, 'test row count or duplicate key'
assert A.index.equals(view.get_index()), 'prediction order differs from test input order'
assert A.index.sort_values().equals(Y.index.sort_values()), 'label keys differ from prediction keys'
labels=Y.sort_index().to_numpy(dtype='<f8',copy=True)
labels[np.isnan(labels)]=np.nan
assert sha(labels.tobytes())=='49ecdd170144c604405506d53958345f78ce63db2cb09bc8e1bad3ca2737b4ea', 'archived label values differ'
assert sha(pd.util.hash_pandas_object(A.index).values.astype('<u8').tobytes())=='6df9e09f9480278ee0844442b7502a6667690d29f088f5859b3962ab2fcbd8ec'
digest=hashlib.sha256()
for i in range(0,len(A),1024):
    a=np.ascontiguousarray(view[np.arange(i,min(i+1024,len(A)))],dtype='<f8'); a[np.isnan(a)]=np.nan; digest.update(a.tobytes())
assert digest.hexdigest()=='41dbd1fcffd7df5229ace1afc73669d1243e89941b50fe98545eb28ecc2536fb'
# Match the fingerprinted A100 predict() DataLoader, including float conversion after transfer.
from torch.utils.data import DataLoader, Subset
bs=m.batch_size
sizes=[min(bs,len(A)-i) for i in range(0,len(A),bs)]
emit('native_partition',[bs,len(sizes),sizes[-1]])
with torch.no_grad():
    for i in (0,(len(sizes)-1)*bs):
        loader=DataLoader(Subset(view,range(i,min(i+bs,len(A)))),batch_size=bs,num_workers=m.n_jobs)
        data=next(iter(loader)); x=data[:,:,:-1].to(m.device).float()
        actual=net(x).detach().cpu().numpy().reshape(-1); saved=A.iloc[i:i+len(x)].values
        assert np.array_equal(actual,saved), (i,len(x),float(np.max(np.abs(actual-saved))))
r=net.rnn; coverage=[]
assert r.num_layers==2 and r.hidden_size==64 and r.batch_first and not r.bidirectional and r.bias
def sequence(u):
    assert not net.training and u.is_cuda and u.shape[1:]==(20,20)
    coverage.append(len(u)); last=[]
    for j in range(2):
        wi,wh,bi,bh=[getattr(r,k+'_l'+str(j)) for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
        h=u.new_zeros(len(u),64); states=[]
        for g in linear(u,wi,bi).unbind(1):
            a,b,c=g.chunk(3,1); d,e,f=linear(h,wh,bh).chunk(3,1)
            z=(b+e).sigmoid(); h=(1-z)*(c+(a+d).sigmoid()*f).tanh()+z*h; states.append(h)
        u=torch.stack(states,1); last.append(h)
    return u,torch.stack(last)
r.forward=sequence
with torch.no_grad(): E=m.predict(ds)
assert coverage==sizes and E.index.equals(A.index) and np.isfinite(E).all()
E.to_pickle(O/'E_pred.pkl'); emit('batches',[bs,len(coverage),coverage[-1]])
pc=copy.deepcopy(cfg['port_analysis_config']); pc['strategy']['kwargs']['signal']=E.to_frame('score')
executor=pc.get('executor') or dict(module_path='qlib.backtest.executor',kwargs=dict(time_per_step='day',generate_portfolio_metrics=True),**{'class':'SimulatorExecutor'})
port,ind=backtest(executor=executor,strategy=pc['strategy'],**pc['backtest'])
report,pos=port['1day']; obj=ind['1day'][1]; pd.to_pickle((report,pos,obj),O/'E_business.pkl')
ic,ric=calc_ic(E,Y); metrics=dict(IC=ic.mean(),ICIR=ic.mean()/ic.std(),**{'Rank IC':ric.mean(),'Rank ICIR':ric.mean()/ric.std()})
for tag,x in [('without',report['return']-report['bench']),('with',report['return']-report['bench']-report['cost'])]:
    metrics.update({f'1day.excess_return_{tag}_cost.{k}':float(v) for k,v in risk_analysis(x,freq='1day')['risk'].items()})
assert len(metrics)==14 and len(report)==871
emit('E_metrics',metrics)
series={'A':A,'E':E}
if (T/'B_pred.pkl').is_file():
    t=pd.read_pickle(T/'B_pred.pkl'); assert t.index.equals(A.index) and np.isfinite(t).all()
    assert float((t-A).abs().max())==0.00015240907669067383
    assert float(t.xs('2019-06-18',level='datetime')['SH601211'])==0.10626708716154099
    series['T']=t
else: emit('T_prediction_pairs','UNKNOWN: archived B_pred.pkl unavailable')
def stats(x):
    a=np.asarray(x,dtype='float64'); assert np.isfinite(a).all()
    return [float(abs(a).max()),float(abs(a).mean()),float(np.sqrt(np.mean(a*a)))]
ranks={}; daily={}; pair=['SH601211','SZ002475']
for name,s in series.items():
    ranks[name]=s.sort_index().groupby(level='datetime').rank(method='first',ascending=False)
    daily[name]=pd.concat(calc_ic(s,Y),axis=1); daily[name].columns=['IC','RankIC']
    v=s.xs('2019-06-18',level='datetime').loc[pair]; rank=ranks[name].xs('2019-06-18',level='datetime').loc[pair]
    emit('witness_'+name,[v.tolist(),float(v.iloc[0]-v.iloc[1]),rank.tolist()])
for left,right in [('A','E'),('A','T'),('T','E')]:
    if right not in series or left not in series: continue
    a,b=ranks[left],ranks[right]; rank=(a!=b); top=(a<=50)!=(b<=50)
    delta=daily[right]-daily[left]; delta.to_pickle(O/(left+right+'_daily.pkl'))
    emit(left+right,[stats(series[right].astype(float)-series[left]),int(rank.sum()),int(rank.groupby(level='datetime').any().sum()),int(top.sum()),int(top.groupby(level='datetime').any().sum()),{k:[int(v.ne(0).sum()),stats(v)] for k,v in delta.items()}])
if 'T' in ranks:
    at=ranks['A']!=ranks['T']; ae=ranks['A']!=ranks['E']
    emit('rank_overlap_AT_AE',[int((at&ae).sum()),int((at&ae&(ranks['E']==ranks['T'])).sum())])
old=pd.read_pickle(F/'positions_normal_1day.pkl'); oldobj=pd.read_pickle(F/'indicators_normal_1day_obj.pkl')
def holds(p): return {k:float(p.get_stock_amount(k)) for k in p.get_stock_list()}
def orders(o,d,keys):
    rec=o.order_indicator_his[d].data
    return pd.DataFrame({k:pd.Series(rec[k].data,index=rec[k].index.tolist()) for k in keys}).sort_index()
assert set(old)==set(pos)==set(report.index)
for kind in ['members','quantities','orders','fills']:
    changed=[]
    for d in sorted(pos):
        a,b=holds(old[d]),holds(pos[d])
        if kind=='members': differs=set(a)!=set(b)
        elif kind=='quantities': differs=a!=b
        else:
            keys=['amount','trade_dir'] if kind=='orders' else ['deal_amount','trade_dir','trade_price']
            differs=not orders(oldobj,d,keys).equals(orders(obj,d,keys))
        if differs: changed.append(str(d.date()))
    emit('AE_'+kind,[len(changed),next(iter(changed),None)])
for name,o in [('A',oldobj),('E',obj)]:
    tab=orders(o,pd.Timestamp('2019-06-19'),['amount','deal_amount','trade_dir','trade_price'])
    emit('trade_'+name,json.loads(tab.reindex(pair).to_json(orient='index',double_precision=15)))
def basket(names): return sha('\n'.join(sorted(map(str,names))).encode())[:16]
for name in ranks:
    top=ranks[name][ranks[name]<=50]; topmap={str(d.date()):basket(g.index.get_level_values('instrument')) for d,g in top.groupby(level='datetime')}
    emit('top50_calendar_'+name,sha(json.dumps(topmap,sort_keys=True).encode()))
for name,positions in [('A',old),('E',pos)]:
    emit('holding_calendar_'+name,sha(json.dumps({str(d.date()):basket(p.get_stock_list()) for d,p in positions.items()},sort_keys=True).encode()))
emit('T_order_fill_quantity_pairs','UNKNOWN: historical T replay saved predictions, daily deltas and summaries, no order/position objects')
PY
grep '^RESULT ' "$out/run.log"
)
