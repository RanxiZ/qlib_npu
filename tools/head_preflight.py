import copy,json,time,sys
from pathlib import Path
import torch,torch_npu,qlib
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
from head_candidate import forward

torch.npu.matmul.allow_hf32=False
cfg=YAML(typ="safe").load(Path(sys.argv[1]))
qlib.init(**cfg["qlib_init"])
m=init_instance_by_config(cfg["task"]["model"])
ds=init_instance_by_config(cfg["task"]["dataset"])
class Done(Exception): pass
def inspect(loader):
    alt=copy.deepcopy(m.GRU_model)
    alt.fc_out.forward=forward.__get__(alt.fc_out)
    opt=torch.optim.Adam(alt.parameters(),lr=m.lr)
    for i,(data,w) in enumerate(loader):
        x=data[:,:,:-1].float().to(m.device); y=data[:,-1,-1].to(m.device); w=w.to(m.device)
        if i==0:
            saved=[]
            hook=m.GRU_model.fc_out.register_forward_pre_hook(lambda _,args:saved.append(args[0].detach()))
            with torch.no_grad(): m.GRU_model(x)
            hook.remove()
            h=saved[0].requires_grad_(); layer=m.GRU_model.fc_out
            g=torch.ones_like(h[:,:1])/h.shape[0]
            def head(use):
                out=forward(layer,h) if use else layer(h)
                return out,torch.autograd.grad(out,(h,layer.weight,layer.bias),g)
            a,ga=head(False); b,gb=head(True)
            assert torch.equal(a,b) and torch.equal(ga[0],gb[0]) and torch.equal(ga[2],gb[2])
            assert h.shape==(800,64) and h.dtype==torch.float32
            def timed(use):
                for _ in range(10): head(use)
                torch.npu.synchronize(); t=time.monotonic()
                for _ in range(100): head(use)
                torch.npu.synchronize(); return (time.monotonic()-t)/100
            import statistics
            ts={v:[] for v in (False,True)}
            for use in (False,True,True,False,False,True): ts[use].append(timed(use))
            projected=381.952+max(0,statistics.median(ts[True])-statistics.median(ts[False]))*614*15
            print("times",ts,"projected",projected,flush=True)
            prof=torch_npu.profiler
            with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU]) as pr: head(True)
            pr.export_chrome_trace("trace.json")
            assert projected<=453.141
        for net,op in ((m.GRU_model,m.train_optimizer),(alt,opt)):
            op.zero_grad(); pred=net(x); m.loss_fn(pred,y,w).backward()
            torch.nn.utils.clip_grad_value_(net.parameters(),3.0); op.step()
        def snap(net,op):
            p=net.fc_out.weight; st=op.state[p]
            k=int(st["step"].item()); mm=st["exp_avg"].double().cpu(); vv=st["exp_avg_sq"].double().cpu()
            upd=m.lr*(mm/(1-.9**k))/((vv/(1-.999**k)).sqrt()+1e-8)
            return [p.grad,st["exp_avg"],st["exp_avg_sq"],upd,p]
        diffs=[float((a.detach().cpu().double()-b.detach().cpu().double()).abs().max()) for a,b in zip(snap(m.GRU_model,m.train_optimizer),snap(alt,opt))]
        print("closed_loop",i+1,diffs,flush=True)
        if i==15: raise Done
m.train_epoch=inspect
try: m.fit(ds)
except Done: print("PRECHECK_FINISHED")
