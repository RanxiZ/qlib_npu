import sys,json,torch,os
device=os.environ.get("PROBE_DEVICE","cpu")
if device=="npu": import torch_npu
from pathlib import Path
torch.set_num_threads(1)
root=Path(sys.argv[1])
for start in (0,2456):
    load=lambda j:torch.load(root/f'before_{j}.pt',map_location='cpu',weights_only=True)
    s=load(start);keys=list(s); real=[v[0].to(device).clone() for v in s.values()]
    scratch=[torch.zeros_like(p) for p in real]; plain=[p.clone() for p in real]; comp=[p.clone() for p in real];err=[torch.zeros_like(p) for p in real]
    ref=[p.cpu().double() for p in real]
    opts=[torch.optim.Adam(ps,lr=.0002,foreach=(True if device=="cpu" else None)) for ps in (real,scratch,ref)]
    for opt,ps in zip(opts,(real,scratch,ref)):
        for k,p in zip(keys,ps):
            if start:opt.state[p]={n:(v.clone() if n=='step' else v.to(p).clone()) for n,v in s[k][2].items()}
    for j in range(16):
        z=load(start+j)
        for ps,opt in zip((real,scratch,ref),opts):
            for k,p in zip(keys,ps):p.grad=z[k][1].to(p)
            opt.step()
        torch._foreach_add_(plain,scratch); y=torch._foreach_sub(scratch,err); new=torch._foreach_add(comp,y);err=torch._foreach_sub(torch._foreach_sub(new,comp),y);comp=new;torch._foreach_zero_(scratch)
    rms=lambda ps:torch.cat([(p.cpu().double()-r).flatten() for p,r in zip(ps,ref)]).square().mean().sqrt().item()
    assert all(torch.equal(opts[0].state[p][k],opts[1].state[q][k]) for p,q in zip(real,scratch) for k in ('step','exp_avg','exp_avg_sq'))
    print(json.dumps(dict(start=start,n=16,native=rms(real),scratch_plain=rms(plain),scratch_comp=rms(comp),state_equal=True)))
