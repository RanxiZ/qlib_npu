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
def first(m,loader):
    data,weight=next(iter(loader))
    assert [sha(v.contiguous().numpy().tobytes()) for v in (data,weight)]==['4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400','e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c']
    net=m.ALSTM_model
    parts={k:{n:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
    assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    from torch_npu.profiler import profile,ProfilerActivity
    with torch.no_grad():
        z=data[:,:,:-1].to(m.device).float()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU]) as pr:
            pp=net.net.fc_in(z); xx=net.net.act(pp);torch.npu.synchronize()
        pr.export_chrome_trace('upstream.json')
        z,w,bias=[t.detach().cpu().contiguous() for t in (z,net.net.fc_in.weight,net.net.fc_in.bias)]
        ref=torch.nn.functional.linear(z.double(),w.double(),bias.double())
        ids=torch.linspace(0,ref.numel()-1,32,dtype=torch.int64)
        out={}
        for name,t,rr in [('P',pp,ref),('X',xx,ref.tanh())]:
            t=t.cpu().contiguous(); delta=t.double()-rr
            out[name]=dict(sha=sha(t.numpy().tobytes()),rms=float(delta.square().mean().sqrt()),max=float(delta.abs().max()),coords=t.flatten()[ids].tolist(),reference_sha=sha(rr.contiguous().numpy().tobytes()),reference_coords=rr.flatten()[ids].tolist())
        print('UPSTREAM',json.dumps(dict(operands=[sha(t.numpy().tobytes()) for t in (z,w,bias)],shape=list(z.shape),strides=list(z.stride()),hf32=torch.npu.matmul.allow_hf32,outputs=out)),flush=True)
    raise Done()
class Done(Exception):pass
mod.ALSTM.train_epoch=first
sys.argv=['qrun',str(cfg)]
try:cli.run()
except Done:print('STOP_NO_UPDATE',flush=True)
