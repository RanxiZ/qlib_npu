"""Offline fixed-gradient counterfactual, CPU Adam arithmetic proxy. No optimizer training."""
import json, math
from pathlib import Path
import numpy as np, torch, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
torch.set_num_threads(1)
torch.backends.mkldnn.enabled=False
base=Path('/workspace/gru_alignment')
cfg=YAML(typ='safe').load(base/'GRU-N01_qf3bn2t1/npu.yaml')
qlib.init(**cfg['qlib_init'])
ds=init_instance_by_config(cfg['task']['dataset'])
view=ds.prepare('valid',col_set=['feature','label'],data_key='infer')
view.config(fillna_type='ffill+bfill')
idx=view.get_index(); dates=idx.get_level_values('datetime'); days=dates.unique().sort_values()
ids=[]
for j in np.linspace(0,len(days)-1,16,dtype=int):
    rows=np.flatnonzero(dates==days[j])
    ids.extend(sorted(rows,key=lambda k:idx[k][1])[:2])
x=torch.from_numpy(np.ascontiguousarray(view[np.array(ids)][:,:,:-1])).double()
def read(i):
    return torch.load(base/f'p2_order_retry_N5hi2R/before_{i}.pt',map_location='cpu',weights_only=True)
def scores(p):
    rnn=torch.nn.GRU(20,64,2,batch_first=True).double()
    rnn.load_state_dict({k[4:]:v for k,v in p.items() if k.startswith('rnn.')})
    return torch.nn.functional.linear(rnn(x)[0][:,-1],p['fc_out.weight'],p['fc_out.bias']).flatten()
def rms(x):return float(x.square().mean().sqrt())
with torch.no_grad():
 for start in (0,2456):
    state=read(start); exact={}; comp={}; err={}; corrections={}
    for k,(p,g,s) in state.items():
        zero=torch.zeros_like(p); m=s.get('exp_avg',zero); v=s.get('exp_avg_sq',zero)
        exact[k]=[p.double(),m.double(),v.double(),m.clone(),v.clone()]
        comp[k]=p.clone();err[k]=zero;corrections[k]=[torch.zeros_like(p,dtype=torch.float64) for _ in range(4)]
    for j in range(16):
        for k,(_,g,_) in read(start+j).items():
            p,m,v,m32,v32=exact[k]; g64=g.double(); step=start+j+1
            m.lerp_(g64,.1); v.mul_(.999).addcmul_(g64,g64,value=.001)
            m32.lerp_(g,.1);v32.mul_(.999).addcmul_(g,g,value=.001)
            scale=-.0002/(1-.9**step); root=math.sqrt(1-.999**step)
            def update(a,b):return scale*(a/(b.sqrt()/root+1e-8))
            u=update(m,v); um=update(m32.double(),v); uv=update(m32.double(),v32.double())
            uf=torch.zeros_like(g).addcdiv_(m32,v32.sqrt().div_(root).add_(1e-8),value=scale)
            y=uf-err[k]; new=comp[k]+y
            for acc,t in zip(corrections[k],(um-u,uv-um,uf.double()-uv,new.double()-comp[k].double()-uf.double())): acc.add_(t)
            err[k]=(new-comp[k])-y;comp[k]=new;p.add_(u)
    ref={k:v[0] for k,v in exact.items()}; target=scores(ref); actual=scores({k:p.double() for k,p in comp.items()})
    closure=max(float((comp[k].double()-p-sum(corrections[k])).abs().max()) for k,p in ref.items())
    def stats(e):return dict(score_rms=rms(e),pair_rms=rms(e[::2]-e[1::2]),pair_signed=[float(v) for v in (e[::2]-e[1::2])])
    print('WINDOW',json.dumps(dict(start=start,closure=closure,total=stats(actual-target),terms={name:stats(scores({k:p+corrections[k][i] for k,p in ref.items()})-target) for i,name in enumerate(('first_moment','second_moment','increment','writeback'))})),flush=True)
