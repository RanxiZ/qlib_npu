(
set -eu
echo ALSTM_MSPEC13_BEGIN
trap 'echo "ALSTM_MSPEC13_END status=$?"' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 PYTHONHASHSEED=0
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
cd "$(mktemp -d /tmp/alstm10.XXXXXX)"; echo "LOCAL $PWD"
/usr/bin/python -u - >probe.log 2>&1 <<'PY' || { tail -15 probe.log; exit 1; }
import copy,hashlib,json
from pathlib import Path
import torch,qlib
import torch.nn.functional as F
from torch.profiler import profile,ProfilerActivity,record_function
from qlib.utils import init_instance_by_config
from qlib.contrib.model import pytorch_alstm_ts as mod
from ruamel.yaml import YAML
sha=lambda b:hashlib.sha256(b).hexdigest()
finger=lambda t:sha(t.detach().cpu().contiguous().numpy().tobytes())
p=Path('/home/h60072769/alstm_phase2_evidence/native_seed_20261123/seeded.yaml')
assert sha(p.read_bytes())=='e9acbd1e3b9e9061df13b9e90ce51ce456adaaed1a973dd42945a849c8060bb4'
assert sha(Path(mod.__file__).read_bytes())=='74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362'
assert torch.__version__=='2.10.0a0+b4e4ee81d3.nv25.12' and torch.backends.cudnn.version()==91700
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
cfg=YAML(typ='safe',pure=True).load(p.read_text()); qlib.init(**cfg['qlib_init'])
m=init_instance_by_config(cfg['task']['model']); ds=init_instance_by_config(cfg['task']['dataset'])
class Stop(Exception): pass
def first(loader):
    data,weight=next(iter(loader))
    ids=[finger(data),finger(weight)]
    assert ids==['4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400','e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c'],ids
    original=m.ALSTM_model
    parts={k:{n:[str(v.dtype),list(v.shape),finger(v)] for n,v in seq} for k,seq in [('parameters',original.named_parameters()),('buffers',original.named_buffers())]}
    assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    assert m.seed==20261123 and m.train_optimizer.state=={} and torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name(0)
    x=data[:,:,:-1].to(m.device).float(); y=data[:,-1,-1].to(m.device); weight=weight.to(m.device)
    net=original
    with torch.no_grad():
        z=x
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as pr:
            P=net.net.fc_in(z); X=net.net.act(P);torch.cuda.synchronize()
        pr.export_chrome_trace('upstream.json')
        z,w,b=[t.detach().cpu().contiguous() for t in (z,net.net.fc_in.weight,net.net.fc_in.bias)]
        ref=F.linear(z.double(),w.double(),b.double()); ids=torch.linspace(0,ref.numel()-1,32,dtype=torch.int64)
        print('RESULT OPERANDS',[finger(t) for t in (z,w,b)],list(z.shape),list(z.stride()),'TF32',torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        for name,t,rr in [('P',P,ref),('X',X,ref.tanh())]:
            t=t.cpu().contiguous();delta=t.double()-rr
            print('RESULT',name,'sha',finger(t),'rms_max',float(delta.square().mean().sqrt()),float(delta.abs().max()),'coords',t.flatten()[ids].tolist(),'REF_SHA',finger(rr),'ref',rr.flatten()[ids].tolist())
        print('RESULT PATH',[(e.name,e.input_shapes,[k.name for k in e.kernels]) for e in pr.events() if e.kernels])
        print('RESULT PASS upstream_only')
    raise Stop
m.train_epoch=first
try: m.fit(ds)
except Stop: pass
else: raise RuntimeError('first batch boundary missing')
PY
grep '^RESULT ' probe.log
)
