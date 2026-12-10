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
from first_layer import input_projection_only
from torch.utils.data import BatchSampler, RandomSampler

assert sha(Path('first_layer.py').read_bytes())=='36de0397a4bcc0c418626f508eb05af73776164066e5760bd7a27a4ab22748fe'
print('SOURCE',sha(Path(__file__).read_bytes()),sha(Path(npu_rnn.__file__).read_bytes()),flush=True)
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
def first(m,loader):
    net=m.ALSTM_model
    parts={k:{n:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
    assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    assert m.seed==20261123 and type(m.train_optimizer) is torch.optim.Adam and not m.train_optimizer.state
    assert isinstance(net.rnn,torch.nn.GRU) and net.rnn.num_layers==2 and m.pred_batch_size==16000
    assert all(p.requires_grad for p in net.parameters())
    def batches():
        for i,b in enumerate(loader):
            if i==0:
                assert [sha(v.contiguous().numpy().tobytes()) for v in b]==['4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400','e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c']
            yield b
            if i==0:
                assert len(m.train_optimizer.state)==15 and calls[('native_train',800)]==2 and not torch.npu.matmul.allow_hf32
                print('FIRST_UPDATE_VERIFIED',flush=True)
    mod.ALSTM.train_epoch=orig
    return orig(m,batches())
mod.ALSTM.train_epoch=first
native=npu_rnn.gru_layer_forward
predict=mod.ALSTM.predict
production_calls=0
def watch_native(x,*args):
    assert not torch.npu.matmul.allow_hf32
    calls[('native_train' if torch.is_grad_enabled() else 'native_eval',len(x))]+=1
    return native(x,*args)
npu_rnn.gru_layer_forward=watch_native
def production(m,dataset,segment='test'):
    global production_calls
    if segment!='test':
        return predict(m,dataset,segment)
    assert production_calls==0 and m.fitted and not torch.npu.matmul.allow_hf32
    production_calls+=1
    net=m.ALSTM_model
    names={id(getattr(net.rnn,f'weight_{kind}_l{i}')):f'L{i}.{kind}' for kind in ('ih','hh') for i in range(2)}
    def observed(x,w,b=None):
        name=names.get(id(w),'other')
        assert bool(torch.npu.matmul.allow_hf32)==(name=='L0.ih'),name
        calls[(name,torch.is_grad_enabled(),len(x))]+=1
        return linear(x,w,b)
    F.linear=observed
    npu_rnn.gru_layer_forward=native
    try:
        with input_projection_only(npu_rnn,net.rnn,torch.npu.matmul):
            return predict(m,dataset,segment)
    finally:
        npu_rnn.gru_layer_forward=watch_native
        F.linear=linear
        assert not torch.npu.matmul.allow_hf32
mod.ALSTM.predict=production
sys.argv=['qrun',str(cfg)]
try:
    cli.run()
finally:
    npu_rnn.gru_layer_forward=native
    BatchSampler.__iter__=sampler_iter
    mod.ALSTM.predict=predict
assert production_calls==1 and calls['native_train',800] and calls['native_eval',800]
for name,per in [('L0.ih',1),('L0.hh',20),('L1.ih',1),('L1.hh',20),('other',4)]:
    assert calls[(name,False,16000)]==16*per and calls[(name,False,5207)]==per
print('COVERAGE',calls,'PEAK_BYTES',torch.npu.max_memory_allocated(),flush=True)
