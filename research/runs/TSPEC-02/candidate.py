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
def fused(x,wi,wh,bi,bh):
    assert x.device.type=="npu"
    calls[(torch.is_grad_enabled(),len(x))]+=1
    h = x.new_zeros(x.shape[0],wh.shape[1])
    seq = []
    for gates in F.linear(x,wi).unbind(1):
        h,_ = torch.ops.aten._thnn_fused_gru_cell(gates,F.linear(h,wh),h,bi,bh)
        seq.append(h)
    return torch.stack(seq,dim=1)

npu_rnn.gru_layer_forward=fused
print('SOURCE',sha(Path(__file__).read_bytes()),flush=True)
if sys.argv[1]=='preflight':
    conf=cli.YAML(typ='safe',pure=True).load(cfg.read_text())
    model=init_instance_by_config(conf['task']['model'])
    with torch.no_grad():
        for size in (16000,5207):
            p=model.ALSTM_model.eval()(torch.zeros(size,20,20,device=model.device))
            assert len(p)==size and p.isfinite().all() and calls[(False,size)]==2
    print('PREFLIGHT',calls,flush=True)
    sys.exit()
orig=mod.ALSTM.train_epoch
def first(m,loader):
    net=m.ALSTM_model
    parts={k:{n:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
    assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    assert m.seed==20261123 and type(m.train_optimizer) is torch.optim.Adam and not m.train_optimizer.state
    def batches():
        for i,b in enumerate(loader):
            if i==0:
                assert [sha(v.contiguous().numpy().tobytes()) for v in b]==['4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400','e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c']
            yield b
            if i==0:
                assert len(m.train_optimizer.state)==15 and calls[(True,800)]==2
                print('FIRST_UPDATE_VERIFIED',flush=True)
    mod.ALSTM.train_epoch=orig
    return orig(m,batches())
mod.ALSTM.train_epoch=first
sys.argv=['qrun',str(cfg)]
cli.run()
print('COVERAGE',calls,'PEAK_BYTES',torch.npu.max_memory_allocated(),flush=True)
assert calls[(False,16000)]==32 and calls[(False,5207)]==2
