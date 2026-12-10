"""First 16 GRU updates, independent gradients on each branch, FP64 diagnostic reference."""
import copy,json,time,statistics,sys
from pathlib import Path
import qlib,torch,torch_npu
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
torch.npu.matmul.allow_hf32=False
torch.set_num_threads(2)
cfg=YAML(typ="safe").load(Path(sys.argv[1]))
qlib.init(**cfg["qlib_init"])
m=init_instance_by_config(cfg["task"]["model"]); ds=init_instance_by_config(cfg["task"]["dataset"])
class Done(Exception): pass
def inspect(loader):
    native=m.GRU_model; comp=copy.deepcopy(native); plain=copy.deepcopy(native); ref=copy.deepcopy(native).cpu().double()
    models=[native,plain,comp,ref]; params=[list(net.parameters()) for net in models]
    scratch=[[torch.zeros_like(p) for p in pp] for pp in params[1:3]]
    opts=[m.train_optimizer,*[torch.optim.Adam(pp,lr=m.lr) for pp in [*scratch,params[3]]]]
    err=[torch.zeros_like(p) for p in params[2]]
    @torch.no_grad()
    def update(j):
        if j in (0,3): opts[j].step(); return
        q=scratch[j-1]; pp=params[j]
        for dest,p in zip(q,pp): dest.grad=p.grad
        opts[j].step()
        if j==1: torch._foreach_add_(pp,q)
        else:
            y=torch._foreach_sub(q,err); new=torch._foreach_add(pp,y)
            torch._foreach_copy_(err,torch._foreach_sub(torch._foreach_sub(new,pp),y));torch._foreach_copy_(pp,new)
        torch._foreach_zero_(q)
    for i,(data,w) in enumerate(loader):
        x=data[:,:,:-1].float(); y=data[:,-1,-1];xd=x.to(m.device);yd=y.to(m.device);wd=w.to(m.device)
        for j,net in enumerate(models):
            net.zero_grad(set_to_none=True)
            if j==3: pred=ref.fc_out(ref.rnn(x.double())[0][:,-1]).flatten();loss=m.loss_fn(pred,y.double(),w.double())
            else: loss=m.loss_fn(net(xd),yd,wd)
            loss.backward();torch.nn.utils.clip_grad_value_(params[j],3.)
            if j==0 and i==0:
                s=torch.load(Path(sys.argv[2])/'before_0.pt',map_location='cpu',weights_only=True)
                assert all(torch.equal(p.cpu(),s[k][0]) and torch.equal(p.grad.cpu(),s[k][1]) for k,p in net.named_parameters())
            update(j)
        if i in (0,3,7,15):
            diffs=[torch.cat([(p.detach().cpu().double()-r.detach()).flatten() for p,r in zip(pp,params[3])]) for pp in params[:3]]
            print('window',i+1,[float(d.square().mean().sqrt()) for d in diffs],flush=True)
        if i==15: break
    ts={0:[],2:[]}
    for j in (0,2,2,0,0,2):
        for _ in range(10):update(j)
        torch.npu.synchronize();t=time.perf_counter()
        for _ in range(100):update(j)
        torch.npu.synchronize();ts[j].append((time.perf_counter()-t)/100)
    print('perf',ts,'projection',381.952+(statistics.median(ts[2])-statistics.median(ts[0]))*614*15,flush=True)
    raise Done
m.train_epoch=inspect
try:m.fit(ds)
except Done:print('PASS')
