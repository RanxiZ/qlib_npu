import hashlib,json,sys,time
from collections import Counter
from pathlib import Path
import torch,torch_npu
from torch.nn import functional as F
from qlib.cli import run as cli
from qlib.contrib.model import npu_rnn,pytorch_alstm_ts as mod
from qlib.utils import init_instance_by_config
from torch.utils.data import DataLoader
sha=lambda b:hashlib.sha256(b).hexdigest()
cfg=Path('/workspace/alstm_B_five_20261125/seeded.yaml')
assert sha(cfg.read_bytes())=='5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
assert sha(Path(mod.__file__).read_bytes())=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
assert not torch.npu.matmul.allow_hf32
calls=Counter()
phase="evaluation"
from types import FunctionType, SimpleNamespace
from contextlib import ExitStack
from first_layer import input_projection_only
from torch.utils.data import BatchSampler, RandomSampler
import os
import importlib.util
from identity import read_revision
from linked_layer import run_layer
full_roles=[]
assert os.environ.get('MODEL_DEVICE_QUEUE_OWNER') == 'ALSTM'
manifest = Path('release/manifest.json')
revision = read_revision(manifest, '73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce')
spec = importlib.util.spec_from_file_location('native_act_v2', manifest.resolve().parent / revision['wrapper'])
cell = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cell)
assert sha(Path(npu_rnn.__file__).read_bytes()) == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
print('NATIVEACT_MANIFEST',sha(manifest.read_bytes()),flush=True)

assert sha(Path('first_layer.py').read_bytes())=='36de0397a4bcc0c418626f508eb05af73776164066e5760bd7a27a4ab22748fe'
print('SOURCE',sha(Path(__file__).read_bytes()),sha(Path(npu_rnn.__file__).read_bytes()),flush=True)
stack=ExitStack()
linear=F.linear
sampler_iter=BatchSampler.__iter__
def audited_order(sampler):
    observe=isinstance(sampler.sampler,RandomSampler) and len(sampler)==614
    if not observe:
        yield from sampler_iter(sampler)
        return
    import numpy as np
    h=hashlib.sha256()
    for batch in sampler_iter(sampler):
        h.update(np.asarray(batch,dtype='<i8').tobytes())
        yield batch
    print('TRAIN_ORDER',h.hexdigest(),flush=True)
BatchSampler.__iter__=audited_order
orig=mod.ALSTM.train_epoch
test_epoch = mod.ALSTM.test_epoch
eval_count = 0
def measure_mse(model, loader):
    global eval_count
    started=time.monotonic()
    loss, score = test_epoch(model,loader)
    print("FULL_PHASE_TIME",json.dumps(dict(phase=("train_eval","valid_eval")[eval_count%2],epoch=eval_count//2,seconds=time.monotonic()-started)),flush=True)
    print('NATIVEACT_MSE',json.dumps(dict(epoch=eval_count//2, split=('train','valid')[eval_count%2],
          loss=repr(float(loss)), mse=repr(-float(score)))),flush=True)
    eval_count += 1
    return loss,score
mod.ALSTM.test_epoch = measure_mse
stack.callback(setattr,mod.ALSTM,'test_epoch',test_epoch)
def train_stage(m,loader):
    global phase
    assert phase=="evaluation" and not torch.npu.matmul.allow_hf32
    phase="training"
    def scoped_batches():
        for batch in loader:
            assert not full_roles
            try:
                yield batch
                assert len(full_roles)==2 and all(r.output is not None for r in full_roles)
            finally:
                for role in full_roles: role.close()
                full_roles.clear()
    started=time.monotonic()
    try: return orig(m,scoped_batches())
    finally:
        print("FULL_PHASE_TIME",json.dumps(dict(phase="train",epoch=eval_count//2,seconds=time.monotonic()-started)),flush=True)
        phase="evaluation"
        assert not torch.npu.matmul.allow_hf32

def first(m,loader):
    net=m.ALSTM_model
    parts={k:{n:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
    assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    assert m.seed==20261123 and type(m.train_optimizer) is torch.optim.Adam and not m.train_optimizer.state
    assert isinstance(net.rnn,torch.nn.GRU) and net.rnn.num_layers==2 and m.pred_batch_size==16000
    assert all(p.requires_grad for p in net.parameters())
    names={id(getattr(net.rnn,f'weight_{kind}_l{i}')):f'L{i}.{kind}' for kind in ('ih','hh') for i in range(2)}
    def observed(x,w,b=None):
        name=names.get(id(w),'other')
        assert bool(torch.npu.matmul.allow_hf32)==(name=='L0.ih'), (name,phase)
        calls[(name,torch.is_grad_enabled(),len(x))]+=1
        calls[(phase,name,bool(torch.npu.matmul.allow_hf32))]+=1
        return linear(x,w,b)
    F.linear=observed
    stack.callback(setattr,F,'linear',linear)
    native=npu_rnn.gru_layer_forward
    stack.enter_context(input_projection_only(npu_rnn,net.rnn,torch.npu.matmul))
    l0_dispatch=npu_rnn.gru_layer_forward
    fused_calls=Counter()
    def fused(x,wi,wh,bi,bh):
        assert x.device.type=='npu' and phase=='training' and torch.is_grad_enabled()
        label=names[id(wi)]
        assert not torch.npu.matmul.allow_hf32
        if wi is net.rnn.weight_ih_l1:
            assert not full_roles
            calls[('L1.ih',True,len(x))]+=1
            calls[('training','L1.ih',False)]+=1
            result=run_layer(x,wi,wh,bi,bh,cell=cell.AlignedGRUCell.apply,roles=full_roles)
            fused_calls[label]+=1
            return result
        assert wi is net.rnn.weight_ih_l0
        try:
            torch.npu.matmul.allow_hf32=True
            projected=F.linear(x,wi)
        finally: torch.npu.matmul.allow_hf32=False
        h=x.new_zeros(x.shape[0],wh.shape[1])
        seq=[]
        for gates in projected.unbind(1):
            h=cell.AlignedGRUCell.apply(gates,F.linear(h,wh),h,bi,bh)
            seq.append(h)
        fused_calls[label]+=1
        return torch.stack(seq,dim=1)
    def stage_dispatch(x,wi,wh,bi,bh):
        return (fused if phase=='training' else l0_dispatch)(x,wi,wh,bi,bh)
    npu_rnn.gru_layer_forward=stage_dispatch
    stack.callback(setattr,npu_rnn,'gru_layer_forward',l0_dispatch)
    def backward_flag(grad):
        assert not torch.npu.matmul.allow_hf32
    handles=[p.register_hook(backward_flag) for p in net.parameters()]
    for handle in handles: stack.callback(handle.remove)
    def batches():
        for i,b in enumerate(loader):
            if i==0:
                assert [sha(v.contiguous().numpy().tobytes()) for v in b]==['4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400','e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c']
            yield b
            if i==0:
                assert len(m.train_optimizer.state)==15 and calls[('L0.ih',True,800)]==1 and calls[('training','L1.ih',False)]==1 and fused_calls=={'L0.ih':1,'L1.ih':1} and not torch.npu.matmul.allow_hf32
                assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
                print('FIRST_UPDATE_VERIFIED FUSED_LAYERS',dict(fused_calls),'PARAMETERS',len(m.train_optimizer.state),flush=True)
    mod.ALSTM.train_epoch=train_stage
    return train_stage(m,batches())
mod.ALSTM.train_epoch=first
sys.argv=['qrun',str(cfg)]
publish=npu_rnn.gru_layer_forward
with stack:
    cli.run()
assert npu_rnn.gru_layer_forward is publish and F.linear is linear and not torch.npu.matmul.allow_hf32
for name,per in [('L0.ih',1),('L0.hh',20),('L1.ih',1),('L1.hh',20),('other',4)]:
    assert calls[(name,False,16000)]==16*per and calls[(name,False,5207)]==per
assert calls[('training','L1.ih',False)]>0 and calls[('evaluation','L1.ih',False)]>0
assert not calls[('evaluation','L1.ih',True)] and not calls[('training','L1.ih',True)]
print('COVERAGE',calls,'PEAK_BYTES',torch.npu.max_memory_allocated(),flush=True)
