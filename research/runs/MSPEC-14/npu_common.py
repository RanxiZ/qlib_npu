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
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    z=data[:,:,:-1].float().contiguous()
    fc=m.ALSTM_model.net.fc_in
    P=torch.nn.functional.linear(z.double(),fc.weight.detach().cpu().double(),fc.bias.detach().cpu().double())
    X=P.tanh().float().contiguous()
    W=m.ALSTM_model.rnn.weight_ih_l0.detach().cpu().contiguous()
    bias=m.ALSTM_model.rnn.bias_ih_l0.detach().cpu().contiguous()
    finger=lambda t:sha(t.contiguous().numpy().tobytes())
    assert finger(P)=='0610e9025c8f85e49e278823746e64ee116816cef749429e992413f610cc5876'
    assert finger(P.tanh())=='5820a5500b90dddf559817e22699a2596d123c80902c004dbda4853ff97c8b04'
    from torch_npu.profiler import profile,ProfilerActivity
    def rounded(t):
        b=t.contiguous().view(torch.int32);u=b>>13;v=b&8191
        return ((u+((v>4096)|((v==4096)&((u&1)!=0))).int())*8192).view(torch.float32)
    ref=torch.nn.functional.linear(X.double(),W.double(),bias.double())
    ids=torch.linspace(0,ref.numel()-1,32,dtype=torch.int64)
    x,w,bb=X.to(m.device),W.to(m.device),bias.to(m.device)
    outputs={}
    for tag,flag,xx,ww in [('N',False,x,w),('H',True,x,w),('R',False,rounded(x),rounded(w))]:
        torch.npu.matmul.allow_hf32=flag
        try:
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU]) as pr:
                y=torch.nn.functional.linear(xx,ww,bb);torch.npu.synchronize()
            pr.export_chrome_trace(tag+'.json')
            y=y.detach().cpu().contiguous();delta=y.double()-ref
            outputs[tag]=dict(sha=finger(y),rms=float(delta.square().mean().sqrt()),max=float(delta.abs().max()),coords=y.flatten()[ids].tolist(),flag=flag)
        finally:torch.npu.matmul.allow_hf32=False
    print('COMMON',json.dumps(dict(X=finger(X),W=finger(W),bias=finger(bias),reference=finger(ref),reference_coords=ref.flatten()[ids].tolist(),converted=[finger(rounded(X)),finger(rounded(W))],outputs=outputs)),flush=True)
    raise Done()
class Done(Exception):pass
mod.ALSTM.train_epoch=first
sys.argv=['qrun',str(cfg)]
try:cli.run()
except Done:print('STOP_NO_UPDATE',flush=True)
