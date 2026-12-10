import os,json,hashlib,random,inspect
from pathlib import Path
import numpy as np,torch
from qlib.cli import run as cli
from qlib.contrib.model import pytorch_alstm_ts as mod
from torch.utils.data import BatchSampler,RandomSampler
sha=lambda b:hashlib.sha256(b).hexdigest()
gpu=os.environ['ALSTM_SIDE']=='A100'; seed=20261123; cfg=Path(os.environ['CFG']); src=Path(mod.__file__)
assert sha(cfg.read_bytes())==('c3f1bb33dde95bc5e62e61d8ca37574ba75fdaa2900b8ab1b1690275abb81764' if gpu else '943ecb1b10789e886d6521b6d6e57384782afd263dbfdb8a527967322af8560f')
assert sha(src.read_bytes())==('74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362' if gpu else '24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897')
if gpu: assert 'A100' in torch.cuda.get_device_name(0); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
else: import torch_npu; torch.npu.matmul.allow_hf32=False
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); (torch.cuda if gpu else torch.npu).manual_seed_all(seed)
parser=cli.YAML(typ='safe',pure=True); c=parser.load(cli.render_template(str(cfg))); kw=c['task']['model']['kwargs']; assert kw['lr']==0.001; kw['seed']=seed
with open('workflow.yaml','w') as f: parser.dump(c,f)
from torch.utils.data import get_worker_info
def worker_state(wid):
    i=get_worker_info(); data=(i.seed,repr(random.getstate()),np.random.get_state()[1].tobytes().hex(),torch.get_rng_state().numpy().tobytes().hex()); Path(f'worker_{os.getpid()}_{i.seed}_{wid}.txt').write_text(f'{wid} {i.seed} '+sha(repr(data).encode()))
loader=mod.DataLoader
def observed_loader(*a,**kw):
    assert kw.get('worker_init_fn') is None; return loader(*a,**dict(kw,worker_init_fn=worker_state))
mod.DataLoader=observed_loader
sampler_iter=RandomSampler.__iter__
def all_indices(self):
    tail=[]; h=hashlib.sha256()
    for i in sampler_iter(self):
        tail.append(i)
        if len(tail)==800: h.update(np.asarray(tail,dtype='<i8').tobytes()); tail=[]
        yield i
    print('TAIL',len(tail),sha(np.asarray(tail,dtype='<i8').tobytes()),flush=True)
RandomSampler.__iter__=all_indices
original=BatchSampler.__iter__
def observed(self):
    h=hashlib.sha256(); n=b=0
    for batch in original(self):
        h.update(np.asarray(batch,dtype='<i8').tobytes()); n+=len(batch); b+=1; yield batch
    print('ORDER',type(self.sampler).__name__,n,b,len(self.sampler)-n,h.hexdigest(),flush=True)
BatchSampler.__iter__=observed
init=mod.ALSTM.__init__
def audited(self,*a,**kw):
    init(self,*a,**kw); net=self.ALSTM_model; parts={k:{n:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}; assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3' and not self.train_optimizer.state and self.device.type==('cuda' if gpu else 'npu')
mod.ALSTM.__init__=audited
print('IDENTITY',src,cfg,torch.__version__,flush=True); cli.workflow('workflow.yaml')
