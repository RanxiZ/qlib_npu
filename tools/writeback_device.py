"""Short real-sized writeback probe; no optimizer or production model changes."""
import os,sys,json,time,torch,torch_npu
from pathlib import Path
root=Path(sys.argv[1]); device="npu:0"; torch.set_num_threads(1)
for start in (0,2456):
    load=lambda j:torch.load(root/f"before_{j}.pt",map_location="cpu",weights_only=True)
    s=load(start); pack=lambda ts:torch.cat([t.reshape(-1) for t in ts])
    p=pack(v[0] for v in s.values());m,v=[pack(r[2].get(key,torch.zeros_like(r[0])) for r in s.values()).double() for key in ('exp_avg','exp_avg_sq')]
    a=p.to(device);b=a.clone();e=torch.zeros_like(a);ref=p.double()
    for j in range(16):
        z=load(start+j);g=pack(z[k][1] for k in s).double();m=.9*m+.1*g;v=.999*v+.001*g*g;k=start+j+1
        inc=(-.0002*(m/(1-.9**k))/((v/(1-.999**k)).sqrt()+1e-8)).float()
        ref+=inc.double();u=inc.to(device);a=a+u;y=u-e;c=b+y;e=(c-b)-y;b=c
    err=lambda t:(t.cpu().double()-ref).square().mean().sqrt().item()
    print(json.dumps(dict(start=start,device=str(a.device),plain_rms=err(a),residual_rms=err(b))),flush=True)
