import hashlib,json,sys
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
from explicit_mm import external_only
from first_layer import input_projection_only
from torch.utils.data import BatchSampler, RandomSampler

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
def train_stage(m,loader):
    global phase
    assert phase=="evaluation" and not torch.npu.matmul.allow_hf32
    phase="training"
    try: return orig(m,loader)
    finally:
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
        assert bool(torch.npu.matmul.allow_hf32)==(phase!='production' and (name=='L0.ih' or (name=='L1.ih' and phase=='training'))), (name,phase)
        calls[(name,torch.is_grad_enabled(),len(x))]+=1
        calls[(phase,name,bool(torch.npu.matmul.allow_hf32))]+=1
        return linear(x,w,b)
    F.linear=observed
    stack.callback(setattr,F,'linear',linear)
    native=npu_rnn.gru_layer_forward
    stack.enter_context(input_projection_only(npu_rnn,net.rnn,torch.npu.matmul))
    l0_dispatch=npu_rnn.gru_layer_forward
    def l1_project(x,w,b):
        if x.ndim==2: return F.linear(x,w,b)
        assert x.ndim==3 and x.shape[1:]==(20,64)
        assert phase=='training' and not torch.npu.matmul.allow_hf32
        try:
            torch.npu.matmul.allow_hf32=True
            return F.linear(x,w,b)
        finally: torch.npu.matmul.allow_hf32=False
    l1=FunctionType(native.__code__,dict(native.__globals__,F=SimpleNamespace(linear=l1_project)))
    def stage_dispatch(x,wi,wh,bi,bh):
        target=l1 if phase=='training' and wi is net.rnn.weight_ih_l1 else l0_dispatch
        return target(x,wi,wh,bi,bh)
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
                assert len(m.train_optimizer.state)==15 and calls[('L0.ih',True,800)]==1 and calls[('training','L1.ih',True)]==1 and not torch.npu.matmul.allow_hf32
                print('FIRST_UPDATE_VERIFIED',flush=True)
    mod.ALSTM.train_epoch=train_stage
    return train_stage(m,batches())
mod.ALSTM.train_epoch=first
sys.argv=['qrun',str(cfg)]
publish=npu_rnn.gru_layer_forward
original_predict=mod.ALSTM.predict
original_eval=mod.ALSTM.test_epoch
def record_eval(m,loader):
    values=original_eval(m,loader)
    with Path('eval_values.jsonl').open('a') as stream:
        stream.write(json.dumps([repr(float(v)) for v in values])+'\n')
    return values

def predict_production(m,dataset,segment='test'):
    global phase
    import pandas as pd
    started=__import__('time').perf_counter()
    observations=[]
    active=npu_rnn.gru_layer_forward
    assert phase=='evaluation' and torch.npu.matmul.cube_math_type is None
    phase='production'
    npu_rnn.gru_layer_forward=publish
    try:
        with external_only(m.ALSTM_model,observations):
            predictions=original_predict(m,dataset,segment)
        predictions.to_pickle('candidate_prediction.pkl')
        expected=pd.read_pickle('/workspace/alstm_phase2/Stage1_last_gap_native16/pred.pkl')
        checks=dict(ordered_index=predictions.index.equals(expected.index),
                    batches=[v['batch'] for v in observations]==[[16000,20,20]]*16+[[5207,20,20]],
                    size=len(predictions)==261207)
        Path('prediction_checks.json').write_text(json.dumps(checks))
        assert all(checks.values()),checks
        return predictions
    finally:
        Path('production_observations.json').write_text(json.dumps({'batches':observations,'seconds':__import__('time').perf_counter()-started},indent=2))
        npu_rnn.gru_layer_forward=active
        phase='evaluation'

with stack:
    stack.callback(setattr,mod.ALSTM,'predict',original_predict)
    stack.callback(setattr,mod.ALSTM,'test_epoch',original_eval)
    mod.ALSTM.predict=predict_production
    mod.ALSTM.test_epoch=record_eval
    cli.run()
assert npu_rnn.gru_layer_forward is publish and F.linear is linear and not torch.npu.matmul.allow_hf32
for name,per in [('L0.ih',1),('L0.hh',20),('L1.ih',1),('L1.hh',20),('other',3)]:
    assert calls[(name,False,16000)]==16*per and calls[(name,False,5207)]==per
assert calls[('training','L1.ih',True)]>0 and calls[('evaluation','L1.ih',False)]>0
assert not calls[('evaluation','L1.ih',True)] and not calls[('training','L1.ih',False)]
print('COVERAGE',calls,'PEAK_BYTES',torch.npu.max_memory_allocated(),flush=True)
