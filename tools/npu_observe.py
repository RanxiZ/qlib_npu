"""Isolated protocol-C observation; no production file edits or extra loader pass."""
import hashlib, json, os, random, sys
from pathlib import Path
import numpy as np
import torch, torch_npu
from qlib.contrib.model import GRU_NPU as unused
import importlib
mod=importlib.import_module("qlib.contrib.model.GRU_NPU")
from torch.utils.data import RandomSampler, SequentialSampler, BatchSampler, DataLoader
from qlib.cli.run import run
phase=""
epoch=-1
step=0
def emit(kind,**values):
    with open("audit.jsonl","a") as f: print(json.dumps(dict(kind=kind,epoch=epoch,phase=phase,**values),default=str),file=f)
def digest(b): return hashlib.sha256(b).hexdigest()
def raw(t): return t.detach().cpu().contiguous().numpy().tobytes()
def worker(wid):
    info=torch.utils.data.get_worker_info()
    ns=np.random.get_state()
    fields=[info.seed,digest(repr(random.getstate()).encode()),digest(ns[1].tobytes()+repr((ns[0],*ns[2:])).encode()),digest(raw(torch.get_rng_state()))]
    Path(f"worker_{epoch}_{phase}_{wid}.json").write_text(json.dumps(fields))
def observe_sampler(cls):
    original=cls.__iter__
    def observe(self):
        h=hashlib.sha256();tail=[];length=0
        for idx in original(self):
            tail.append(idx);length+=1
            if len(tail)==800: h.update(np.asarray(tail,dtype="<i8").tobytes());tail=[]
            yield idx
        emit("sampler",n=length,complete=h.hexdigest(),tail=tail)
    cls.__iter__=observe
for cls in (RandomSampler,SequentialSampler): observe_sampler(cls)
batch_iter=BatchSampler.__iter__
def batches(self):
    h=hashlib.sha256();n=0
    for batch in batch_iter(self):
        h.update(np.asarray([len(batch),*batch],dtype="<i8").tobytes());n+=1
        yield batch
    emit("batches",count=n,sha=h.hexdigest())
BatchSampler.__iter__=batches
class Observed(DataLoader):
    def __init__(self,*args,**kwargs):
        assert kwargs.get("worker_init_fn") is None
        super().__init__(*args,**dict(kwargs,worker_init_fn=worker))
    def __iter__(self):
        hs=[hashlib.sha256() for _ in range(4)];n=0
        for data,w in super().__iter__():
            y=data[:,-1,-1]
            for h,v in zip(hs,(w,y,~torch.isnan(y),torch.isfinite(y))): h.update(raw(v))
            n+=1
            yield data,w
        emit("consumed",count=n,hashes=[h.hexdigest() for h in hs])
mod.DataLoader=Observed
net=mod.GRU_NPU
train,test,fit=net.train_epoch,net.test_epoch,net.fit
def train_epoch(self,loader):
    global epoch,phase
    epoch+=1;phase="update"
    assert not torch.npu.matmul.allow_hf32
    return train(self,loader)
def test_epoch(self,loader):
    global phase
    phase="train_eval" if isinstance(loader.sampler,RandomSampler) else "valid"
    result=test(self,loader);emit("score",loss=float(result[0]),score=float(result[1]))
    return result
def observed_fit(self,*a,**kw):
    opt=self.train_optimizer
    assert not opt.state and not torch.npu.matmul.allow_hf32 and not self.use_fp16
    digest_state=hashlib.sha256()
    for k,v in self.GRU_model.state_dict().items():digest_state.update(k.encode()+bytes(1)+raw(v))
    assert digest_state.hexdigest()=="b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a"
    emit("initial",sha=digest_state.hexdigest(),buffers=[k for k,_ in self.GRU_model.named_buffers()],groups=[{k:v for k,v in g.items() if k!="params"} for g in opt.param_groups])
    def before(o,args,kwargs):
        global step
        if step in (0,307,613,4*614) or step<16 or 4*614<=step<4*614+16:
            state={k:(p.detach().cpu(),p.grad.detach().cpu(),{n:v.detach().cpu() if torch.is_tensor(v) else v for n,v in o.state.get(p,{}).items()}) for k,p in self.GRU_model.named_parameters()}
            torch.save(state,f"before_{step}.pt")
        step+=1
    handle=opt.register_step_pre_hook(before)
    try:return fit(self,*a,**kw)
    finally:handle.remove()
net.train_epoch=train_epoch;net.test_epoch=test_epoch;net.fit=observed_fit
torch.npu.matmul.allow_hf32=False
sys.argv[0]="qrun"
sys.exit(run())
