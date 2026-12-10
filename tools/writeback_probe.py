"""Isolate writeback rounding using identical externally fixed Adam increments."""
import json,sys,torch
from pathlib import Path
torch.set_num_threads(1)
root=Path(sys.argv[1])
for start in (0,2456):
    load=lambda j:torch.load(root/f"before_{j}.pt",map_location="cpu",weights_only=True)
    s=load(start); rows={}
    for name,(p,_,state) in s.items():
        key=lambda k:state.get(k,torch.zeros_like(p)).double()
        rows[name]=[p.double(),p.clone(),p.clone(),torch.zeros_like(p),key('exp_avg'),key('exp_avg_sq')]
    for j in range(16):
        for name,(_,grad,_) in load(start+j).items():
            ref,a,b,err,m,v=rows[name];g=grad.double()
            m.mul_(.9).add_(g,alpha=.1);v.mul_(.999).addcmul_(g,g,value=.001)
            k=start+j+1; inc=(-.0002*(m/(1-.9**k))/((v/(1-.999**k)).sqrt()+1e-8)).float()
            ref.add_(inc.double());a.add_(inc); y=inc-err;new=b+y;err.copy_((new-b)-y);b.copy_(new)
        if j in (0,3,7,15):
            x=torch.cat([(r[1].double()-r[0]).flatten() for r in rows.values()]);y=torch.cat([(r[2].double()-r[0]).flatten() for r in rows.values()])
            print(json.dumps(dict(start=start,n=j+1,coordinates=x.numel(),plain_rms=x.square().mean().sqrt().item(),residual_rms=y.square().mean().sqrt().item(),plain_max=x.abs().max().item(),residual_max=y.abs().max().item())))
