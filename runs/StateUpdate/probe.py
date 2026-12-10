import os, json, inspect, subprocess, time, re
from pathlib import Path
import numpy as np, torch, torch_npu, qlib
from torch.nn import functional as F
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model.npu_rnn import gru_layer_forward
torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
root=Path('/workspace/gru_alignment');cfg=YAML(typ='safe').load(root/'GRU-N01_qf3bn2t1/npu.yaml')
qlib.init(**cfg['qlib_init']);ds=init_instance_by_config(cfg['task']['dataset'])
v=ds.prepare('valid',col_set=['feature','label'],data_key='infer');v.config(fillna_type='ffill+bfill')
idx=v.get_index(); dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
ids=[]
for j in np.linspace(0,len(days)-1,8,dtype=int):
    ids.extend(sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32])
x=torch.from_numpy(np.ascontiguousarray(v[np.array(ids)][:,:,:-1]))
src=inspect.getsource(gru_layer_forward); old='(1 - z) * n + z * h'
assert src.count(old)==1
fns={}
for k,expr in dict(A=old,B='n + z * (h - n)',C='h + (1 - z) * (n - h)',L='torch.lerp(n, h, z)').items():
    scope=dict(torch=torch,F=F);exec(src.replace(old,expr),scope);fns[k]=scope['gru_layer_forward']
def run(device):
    for step in (0,2456):
        raw=torch.load(root/f'p2_order_retry_N5hi2R/before_{step}.pt',map_location='cpu',weights_only=True)
        w={k:p for k,(p,g,s) in raw.items()}
        r=torch.nn.GRU(20,64,2,batch_first=True).double()
        r.load_state_dict({k[4:]:p.double() for k,p in w.items() if k.startswith('rnn.')})
        ref_h=r(x.double())[0];ref=F.linear(ref_h[:,-1],w['fc_out.weight'].double(),w['fc_out.bias'].double()).flatten()
        if step==0:
            pairs=[]
            for first in range(0,len(ids),32):
                order=ref[first:first+32].argsort()+first
                gaps=ref[order].diff(); valid=(gaps>0).nonzero().flatten()
                sort=valid[gaps[valid].argsort()]
                pairs.extend([(int(order[j]),int(order[j+1])) for j in [sort[0],sort[len(sort)//2]]])
        a,b=zip(*pairs); gap=ref[list(a)]-ref[list(b)]
        w={k:p.to(device) for k,p in w.items()}
        for k,fn in fns.items():
            h=x.to(device)
            for layer in (0,1):
                h=fn(h,*[w[f'rnn.{name}_l{layer}'] for name in ('weight_ih','weight_hh','bias_ih','bias_hh')])
            e=F.linear(h[:,-1],w['fc_out.weight'],w['fc_out.bias']).flatten().cpu().double()-ref
            delta=e[list(a)]-e[list(b)]
            rms=lambda t:t.square().mean().sqrt().item()
            print('RESULT',json.dumps(dict(device=device,step=step,form=k,score=rms(e),near=rms(delta[::2]),ordinary=rms(delta[1::2]),relative=(delta/gap).abs().tolist(),hidden=[rms(h[:,j].cpu().double()-ref_h[:,j]) for j in (0,9,19)])),flush=True)
with torch.no_grad():
    run('cpu')
    while True:
        smi=subprocess.check_output(['npu-smi','info'],text=True)
        if 'No running processes' in smi or ('Process memory' in smi and not re.search(r'\|\s*0\s+\d+\s+\S+',smi) and not re.search(r'\|\s*0\s+\d+\s*\|',smi)):break
        time.sleep(20)
    torch.npu.matmul.allow_hf32=False
    run('npu')
