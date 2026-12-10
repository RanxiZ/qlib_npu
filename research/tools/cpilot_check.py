import os,io,copy,json,time,random,hashlib,inspect
from pathlib import Path
import numpy as np,torch,qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config as make
from qlib.contrib.model import pytorch_alstm_ts as mod
gpu=os.getenv("SIDE","cuda")=="cuda"
if not gpu: import torch_npu
device="cuda" if gpu else "npu"; api=getattr(torch,device)
if gpu: torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
else: assert not api.matmul.allow_hf32 and api.conv.allow_hf32
root=Path("/tmp/alstm_B_five_20261125" if gpu else "/workspace/alstm_B_five_20261125")
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(Path(mod.__file__).read_bytes())==("74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362" if gpu else "24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897")
cfg=YAML(typ="safe",pure=True).load((root/"seeded.yaml").read_text());qlib.init(**cfg["qlib_init"]);ds=make(cfg["task"]["dataset"])
def view(k):
    v=ds.prepare(k,col_set=["feature","label"],data_key="learn");v.config(fillna_type="ffill+bfill");return v
def batch(v,i):
    a=v[i];return torch.tensor(a[:,:,:-1].copy()).float(),torch.tensor(a[:,-1,-1].copy())
tr,va=view("train"),view("valid");seed=20261123
ids=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed))[:6400].reshape(8,800).numpy()
batches=[batch(tr,i) for i in ids];valid=batch(va,np.linspace(0,len(va)-1,800,dtype=int))
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);api.manual_seed_all(seed);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
cfg["task"]["model"]["kwargs"].update(seed=seed,GPU=0 if gpu else "npu:0");m=make(cfg["task"]["model"]);base=m.ALSTM_model;g,=m.train_optimizer.param_groups
assert (g["lr"],g["betas"],g["eps"],g["weight_decay"],g["amsgrad"])==(.001,(.9,.999),1e-8,0,False)
def digest(t):return [str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())]
parts={k:{n:digest(t) for n,t in items} for k,items in [("parameters",base.named_parameters()),("buffers",base.named_buffers())]}
assert sha(json.dumps(parts,sort_keys=True).encode())=="2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3"
print("identity",device,api.get_device_name(0),torch.__version__,{k:v for k,v in g.items() if k!="params"})
def arm(k):
    n=copy.deepcopy(base);n=n.cpu().double() if k=="oracle" else n
    return n,torch.optim.Adam(n.parameters(),lr=.001)
def update(k,n,o,i):
    x,y=batches[i];p=next(n.parameters());y=y.to(p.device);o.zero_grad()
    m.loss_fn(n(x.to(p)),y,torch.ones_like(y,dtype=torch.double)).backward();ps=list(n.parameters());torch.nn.utils.clip_grad_value_(ps,3.)
    with torch.no_grad():
        if k in ("native","oracle"):o.step();return
        prev=torch._foreach_add(ps,0.);torch._foreach_zero_(ps);o.step()
        if k=="plain":torch._foreach_add_(ps,prev);return
        e=[o.state[p].setdefault("residual",torch.zeros_like(p)) if "residual" not in o.state[p] else o.state[p]["residual"] for p in ps]
        y=torch._foreach_sub(ps,e);new=torch._foreach_add(prev,y);torch._foreach_copy_(e,torch._foreach_sub(torch._foreach_sub(new,prev),y));torch._foreach_copy_(ps,new)
def snap(n,o,i):
    b=io.BytesIO();torch.save((n.state_dict(),o.state_dict(),random.getstate(),np.random.get_state(),torch.get_rng_state(),api.get_rng_state(),i),b);return b.getvalue()
def unpack(b):return torch.load(io.BytesIO(b),weights_only=False)
def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
def rngtick():
    random.random();np.random.random();torch.rand(1);torch.rand(1,device=device)
n,o=arm("comp");update("comp",n,o,0);checkpoint=snap(n,o,1)
for i in (1,2):rngtick();update("comp",n,o,i)
expected=snap(n,o,3);n,o=arm("comp");v,state,py,npst,r,dr,i=unpack(checkpoint)
n.load_state_dict(v);o.load_state_dict(state);random.setstate(py);np.random.set_state(npst);torch.set_rng_state(r);api.set_rng_state(dr)
while i<3:rngtick();update("comp",n,o,i);i+=1
assert same(unpack(expected),unpack(snap(n,o,i)));print("RESUME_PASS",device,i,len(o.state),flush=True)
if gpu:
    outputs={}
    for k in ("oracle","native","plain","comp"):
        n,o=arm(k);p=next(n.parameters());x,y=valid;x=x.to(p);y=y.to(p.device)
        with torch.no_grad():initial=n(x).detach().cpu().double()
        for i in range(8):
            if i==7 and k in ("native","comp"):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:update(k,n,o,i)
                print("DISPATCH",k,sorted({e.key for e in prof.key_averages() if any(t in e.key.lower() for t in ("gru","cudnn","foreach","adam","addcdiv","softmax"))}))
            else:update(k,n,o,i)
        with torch.no_grad():q=n(x);score=-float(m.loss_fn(q,y,torch.ones_like(y,dtype=torch.double)));q=q.cpu().double()
        outputs[k]=(torch.cat([p.detach().cpu().double().flatten() for p in n.parameters()]),q,q-initial,score)
    ref=outputs["oracle"]
    for k,a in outputs.items():print("WINDOW",k,[float((p-r).square().mean().sqrt()) for p,r in zip(a[:3],ref[:3])],a[3],a[3]-ref[3])
