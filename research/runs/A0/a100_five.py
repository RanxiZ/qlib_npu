from pathlib import Path
import collections,datetime,hashlib,json,math,pickle
import numpy as np,pandas as pd
from qlib.cli import run as cli
from qlib.contrib.evaluate import risk_analysis
root=Path('/home/h60072769/qlib/examples'); store=root/'mlruns/513775598495568807'
orig=cli.YAML(typ='safe',pure=True).load(cli.render_template(str(root/'benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml')))
ids='d098173cd2e34ceab49c7e5ebe213a9c a304fa87bcb5459599c31b8c142dd163 a055db0d7c664cb8bb756d9c7ec2b45d f5e3d8b77f754859b12da3df003c0102 92247f68c4e5410bbf03bfa308356f09'.split()
class Node(dict):
    __hash__=object.__hash__; __eq__=object.__eq__
    def __new__(cls,*a,**kw):o=dict.__new__(cls);o.a=a;o.st=None;return o
    def __init__(self,*a,**kw):pass
    def __setstate__(self,state):
        self.st=state
        if type(self).__name__=="ALSTM" and isinstance(state,dict):print("MODEL",state.get("seed"),getattr(state.get("device"),"a",None),type(state.get("train_optimizer")).__name__,type(state.get("ALSTM_model")).__name__)
    def append(self,x):pass
    def extend(self,x):pass
class Data(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n)==('datetime','date'):return datetime.date
        return type(n,(Node,),{})
def read(p):
    with p.open('rb') as f:return Data(f).load()
def bench(p):
    blocks,axes=read(p).st['_mgr'].a; cols=axes[0].a[1]['data'].st[-1]; i=cols.index('bench')
    for v,loc,_ in (bl.a for bl in blocks):
        idx=list(range(len(cols)))[slice(*loc.a)] if type(loc).__name__=='slice' else []
        if i not in idx:continue
        if v.st is None:raw,dt,shape,order=v.a
        else:_,shape,dt,fort,raw=v.st;order='F' if fort else 'C'
        assert dt.a[0] in ('f4','f8') and shape==(len(idx),871) and order in ('C','F')
        dtype=np.dtype(dt.a[0]).newbyteorder(dt.st[1]);return pd.Series(np.frombuffer(raw,dtype).reshape(shape,order=order)[idx.index(i)])
    raise ValueError('unrecognized benchmark block')
for rid in ids:
    d=store/rid;art=d/'artifacts';out={};print('ID',rid,flush=True)
    for key,fn in [('task',lambda:read(art/'task')==orig['task']),('other_config_diff',lambda:[k for c in [read(art/'config')] for k in sorted((set(c)|set(orig))-{'task'}) if c.get(k)!=orig.get(k)])]:
        try:print(key,fn())
        except Exception as e:print(key,'UNKNOWN',type(e).__name__,str(e)[:100])
    for name in ('code_diff.txt','code_cached.txt'):
        p=art/name
        if p.exists():print('PATCH',name,hashlib.sha256(p.read_bytes()).hexdigest(),[l for l in p.read_text(errors='replace').splitlines() if l.startswith('diff --git ')][:20])
    for f in sorted((d/'metrics').iterdir()):
        if f.is_file():
            vs={l.split()[1] for l in f.read_text().splitlines() if len(l.split())>=3}
            if len(vs)==1:out[f.name]=vs.pop()
            else:print('HISTORY',f.name,len(vs))
    try:out.update({'1day.benchmark.'+k:repr(float(v)) for k,v in risk_analysis(bench(art/'portfolio_analysis/report_normal_1day.pkl'),freq='1day').risk.items()})
    except Exception as e:print('BENCH_UNKNOWN',type(e).__name__,str(e)[:120])
    print('VALUES',len(out),json.dumps(out,sort_keys=True),flush=True)
