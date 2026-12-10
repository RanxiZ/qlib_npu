"""Compare the natural best weights and separately the terminal Adam state."""
import io,json,pickle
from pathlib import Path
import pandas as pd
import torch
class CPUReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            return lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(module,name)
base=Path('/workspace/alstm_phase2')
def read(path):
    with path.open('rb') as f: return CPUReader(f).load()
a=read(base/'npu_best.pkl'); artifact,=(base/'candidate01/run01/mlruns').glob('*/*/artifacts')
b=read(artifact/'params.pkl'); rows={}
for (n,x),(name,y) in zip(a.ALSTM_model.named_parameters(),b.ALSTM_model.named_parameters()):
    assert n==name and x.shape==y.shape
    def delta(x,y):
        z=x.detach().double()-y.detach().double()
        return dict(changed=int(z.count_nonzero()),size=z.numel(),max=float(z.abs().max()),mean=float(z.abs().mean()))
    rows[n]={'best_weight':delta(x,y)}
    u=a.train_optimizer.state.get(x,{});v=b.train_optimizer.state.get(y,{})
    if u and v:
        rows[n].update(step=[int(u['step']),int(v['step'])],**{k:delta(u[k],v[k]) for k in ('exp_avg','exp_avg_sq')})
ric=pd.read_pickle(artifact/'sig_analysis/ric.pkl')
print('POST',json.dumps(dict(parameters=rows,rank_mean=ric.mean(),rank_sd=ric.std(),days=len(ric))))
