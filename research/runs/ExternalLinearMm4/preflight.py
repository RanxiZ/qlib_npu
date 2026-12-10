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
from torch.utils.data import BatchSampler, RandomSampler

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

    from explicit_mm import external_project
    from statistics import median
    from torch_npu.profiler import profile, ProfilerActivity
    import time
    progress = {}
    def save():
        Path('preflight.json').write_text(json.dumps(progress, indent=2))
    with torch.no_grad():
        z=data[:,:,:-1].to(m.device).float()
        w,b=net.net.fc_in.weight,net.net.fc_in.bias
        cpu=[t.detach().cpu().contiguous() for t in (z,w,b)]
        gold=F.linear(*(t.double() for t in cpu))
        ids=torch.linspace(0,gold.numel()-1,32,dtype=torch.int64)
        progress.update(operands=[sha(t.numpy().tobytes()) for t in cpu],
                        reference_sha=sha(gold.contiguous().numpy().tobytes()),
                        input_shape=list(z.shape), input_stride=list(z.stride()),
                        input_storage_bytes=z.untyped_storage().nbytes(), arms={})
        save()
        for name,mode,layout in [('current',None,None),('0_view',0,'transpose'),
                                 ('4_view',4,'transpose'),('0_contiguous',0,'contiguous'),
                                 ('4_contiguous',4,'contiguous')]:
            entry={};progress['arms'][name]=entry
            def call():
                return net.net.fc_in(z) if mode is None else external_project(z,w,b,mode,layout,entry)
            try:
                for _ in range(5): call()
                elapsed=[]
                for _ in range(12):
                    torch.npu.synchronize()
                    start=time.perf_counter_ns()
                    out=call()
                    torch.npu.synchronize()
                    elapsed.append((time.perf_counter_ns()-start)/1000)
                c=out.cpu().contiguous()
                err=c.double()-gold
                entry.update(sha=sha(c.numpy().tobytes()), coords=c.flatten()[ids].tolist(),
                             rms=float(err.square().mean().sqrt()), max_abs=float(err.abs().max()),
                             us=elapsed, median_us=median(elapsed), finite=bool(c.isfinite().all()))
                save()
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU]) as pr:
                    call();torch.npu.synchronize()
                trace=Path(f'{name}.trace.json')
                pr.export_chrome_trace(str(trace))
                ev=json.loads(trace.read_text())
                ev=ev if isinstance(ev,list) else ev['traceEvents']
                hardware={str(e['pid']) for e in ev if e.get('name')=='process_name' and 'Ascend Hardware' in str(e.get('args'))}
                entry['kernels']=dict(Counter(e['name'] for e in ev if str(e.get('pid')) in hardware and e.get('ph')=='X'))
            except Exception as exc:
                entry['error']=repr(exc)
            finally:
                save()
    raise Done()
class Done(Exception):pass
mod.ALSTM.train_epoch=first
sys.argv=['qrun',str(cfg)]
try:cli.run()
except Done:print('STOP_NO_UPDATE',flush=True)
