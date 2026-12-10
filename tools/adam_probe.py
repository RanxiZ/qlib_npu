import json, sys, torch, inspect, hashlib
from pathlib import Path
folder=Path(sys.argv[1]); device=sys.argv[2]; torch.set_num_threads(1)
if device=="npu": import torch_npu
def snap(i): return torch.load(folder/f"before_{i}.pt",map_location="cpu",weights_only=True)
def packed(xs): return torch.cat([x.detach().cpu().double().reshape(-1) for x in xs])
def peak(a,b): return float((packed(a)-packed(b)).abs().max())
@torch.no_grad()
def test(start,count,common=None):
    s=snap(start) if common is None else {"bias":(torch.tensor(common[0:1]),None,dict(exp_avg=torch.tensor(common[1:2]),exp_avg_sq=torch.tensor(common[2:3]),step=torch.tensor(float(start))))}
    names=list(s); pars=[torch.nn.Parameter(s[k][0].clone().to(device)) for k in names]
    opt=torch.optim.Adam(pars,lr=.0002); theta=[p.detach().cpu().double() for p in pars]; m=[]; v=[]
    for k,p in zip(names,pars):
        st=s[k][2]; m.append(st.get("exp_avg",torch.zeros_like(s[k][0])).double()); v.append(st.get("exp_avg_sq",torch.zeros_like(s[k][0])).double())
        if start:
            assert st["step"].item()==start
            opt.state[p]={k:(t.clone() if k=="step" else t.clone().to(device)) for k,t in st.items()}
    match=None
    for j in range(count):
        g=[snaprow[1] for snaprow in snap(start+j).values()] if common is None else [torch.tensor([common[3+j]])]
        for i,(p,z) in enumerate(zip(pars,g)):
            assert z.dtype==torch.float32 and z.abs().max()<=3
            p.grad=z.to(device); z=z.double(); t=start+j+1
            m[i]=.9*m[i]+.1*z; v[i]=.999*v[i]+.001*z*z
            theta[i]=theta[i]-.0002*(m[i]/(1-.9**t))/((v[i]/(1-.999**t)).sqrt()+1e-8)
        opt.step()
        if j==0 and common is None and (folder/f"before_{start+1}.pt").exists():
            nxt=snap(start+1);match=peak(pars,[nxt[k][0] for k in names])
        if j in (0,count-1):
            cast=[q.float() for q in theta]
            print("adam",start,j+1,"common" if common else "local",json.dumps(dict(theta=peak(pars,theta),writeback=peak(cast,theta),vs_rounded=peak(pars,cast),m=peak([opt.state[p]["exp_avg"] for p in pars],m),v=peak([opt.state[p]["exp_avg_sq"] for p in pars],v),next_saved=match)),flush=True)
fixture={}
for i in (0,2456):
    p,g,s=snap(i)["fc_out.bias"];fixture[str(i)]=[p.item(),s.get("exp_avg",torch.tensor(0.)).item(),s.get("exp_avg_sq",torch.tensor(0.)).item()]+[snap(i+j)["fc_out.bias"][1].item() for j in range(16)]
if device=="npu": print("fixture",json.dumps(fixture),flush=True)
else: fixture=json.loads(Path(sys.argv[3]).read_text())
for i in (0,2456):
    test(i,16);test(i,16,fixture[str(i)])
for i in (307,613): test(i,1)
