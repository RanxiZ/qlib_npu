import time as _time
_entry=_time.monotonic()
import sys, time, random, hashlib, itertools, inspect
from pathlib import Path
import numpy as np, torch
from qlib.cli.run import run
side,mode,cfg=sys.argv[1:]
if side=="npu":
    import torch_npu
    from qlib.contrib.model.GRU_NPU import GRU_NPU as Model
    dev=torch.npu; dev.matmul.allow_hf32=False
else:
    from qlib.contrib.model.pytorch_gru_ts import GRU as Model
    dev=torch.cuda; torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert torch.backends.cudnn.enabled
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(Path(cfg).read_bytes())=={"npu":"26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5","cuda":"f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375"}[side]
source=Path(inspect.getfile(Model));assert sha(source.read_bytes())=={"npu":"c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594","cuda":"d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c"}[side]
step=torch.optim.Adam.step
@torch.no_grad()
def compensated(opt):
    group,=opt.param_groups; ps=group["params"]; previous=torch._foreach_add(ps,0.0)
    torch._foreach_zero_(ps); step(opt)
    errors=[opt.state[p]["residual"] if "residual" in opt.state[p] else opt.state[p].setdefault("residual",torch.zeros_like(p)) for p in ps]
    inc=torch._foreach_sub(ps,errors); new=torch._foreach_add(previous,inc)
    torch._foreach_copy_(errors,torch._foreach_sub(torch._foreach_sub(new,previous),inc));torch._foreach_copy_(ps,new)
torch.optim.Adam.step=compensated
fit=Model.fit
def checked(m,*a,**kw):
    ps=list(m.GRU_model.parameters()); opt=m.train_optimizer; group,=opt.param_groups
    assert not opt.state and group["weight_decay"]==0 and all(p.dtype==torch.float32 and p.device.type==side for p in ps)
    h=hashlib.sha256()
    for k,v in m.GRU_model.state_dict().items():h.update(k.encode()+bytes(1)+v.detach().cpu().numpy().tobytes())
    assert h.hexdigest()=="b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a"
    print("identity",source,sha(Path(__file__).read_bytes()),torch.__version__,side,sum(p.numel()*4 for p in ps),flush=True)
    return fit(m,*a,**kw)
Model.fit=checked
class Passed(Exception):pass
if mode=="check":
    train=Model.train_epoch
    def probe(m,loader):
        net=m.GRU_model;opt=m.train_optimizer
        def cycle(control):
            digest=hashlib.sha256()
            def batches():
                for data,w in itertools.islice(loader,2):
                    digest.update(data.numpy().tobytes());digest.update(w.numpy().tobytes());yield data,w
            train(m,batches()); score=m.test_epoch(itertools.islice(loader,1))[1]
            epoch,best,stale=control
            return (epoch+1,max(best,score),0 if score>best else stale+1),digest.hexdigest()
        c,_=cycle((0,-float("inf"),0))
        def save(path,ctrl):
            torch.save((net.state_dict(),opt.state_dict(),random.getstate(),np.random.get_state(),torch.get_rng_state(),dev.get_rng_state(),ctrl),path)
        save("resume.pt",c); a,order=cycle(c);save("expected.pt",a)
        params,state,py,n,r,g,c=torch.load("resume.pt",weights_only=False)
        net.load_state_dict(params);opt.load_state_dict(state);random.setstate(py);np.random.set_state(n);torch.set_rng_state(r);dev.set_rng_state(g)
        b,again=cycle(c);save("actual.pt",b)
        assert order==again and a==b
        def same(x,y):
            if isinstance(x,torch.Tensor):return torch.equal(x,y)
            if isinstance(x,np.ndarray):return np.array_equal(x,y)
            if isinstance(x,dict):return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
            if isinstance(x,(tuple,list)):return len(x)==len(y) and all(same(i,j) for i,j in zip(x,y))
            return x==y
        assert same(torch.load("expected.pt",weights_only=False),torch.load("actual.pt",weights_only=False))
        print("RESUME_PASS",order,flush=True);raise Passed
    Model.train_epoch=probe
sys.argv=["qrun",cfg]
try:run()
except Passed:pass

Path("elapsed").write_text(repr(_time.monotonic()-_entry))
