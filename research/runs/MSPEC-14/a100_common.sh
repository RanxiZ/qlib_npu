(
set -eu
echo ALSTM_MSPEC14_BEGIN
trap 'echo "ALSTM_MSPEC14_END status=$?"' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 PYTHONHASHSEED=0
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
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
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    with torch.no_grad():
        z=data[:,:,:-1].float().contiguous()
        P=F.linear(z.double(),net.net.fc_in.weight.detach().cpu().double(),net.net.fc_in.bias.detach().cpu().double())
        assert finger(P)=='0610e9025c8f85e49e278823746e64ee116816cef749429e992413f610cc5876'
        assert finger(P.tanh())=='5820a5500b90dddf559817e22699a2596d123c80902c004dbda4853ff97c8b04'
        X=P.tanh().float().contiguous()
        W=net.rnn.weight_ih_l0.detach().cpu().contiguous();b=net.rnn.bias_ih_l0.detach().cpu().contiguous()
        def rne(t):
            bits=t.contiguous().view(torch.int32);u=bits>>13;v=bits&8191
            return ((u+((v>4096)|((v==4096)&((u&1)!=0))).int())*8192).view(torch.float32)
        assert finger(X)=='642f34a6a3071c66acda402504361d22b8e8fe30d8b9fe264e358efbac87addb' and finger(W)=='0ccb386f78c8560e87355e311d734e446745fb64d86d43ab22bac89a71e2a1ac' and finger(b)=='ae314071173a79dd06d758c17ce86ed103227da045782ee7f77b5b29178c384b'
        print('RESULT IDENTITY',finger(X),finger(W),finger(b),'converted',finger(rne(X)),finger(rne(W)))
        ref=F.linear(X.double(),W.double(),b.double());ids=torch.linspace(0,ref.numel()-1,32,dtype=torch.int64)
        assert finger(ref)=='27e34b8e3288829b711efdedd3d20a53a19f8dcbcc29d4075d88d04953fbaca5'
        print('RESULT REFERENCE',finger(ref),ref.flatten()[ids].tolist())
        x,w,bb=X.cuda(),W.cuda(),b.cuda()
        for tag,flag,xx,ww in [('N',False,x,w),('H',True,x,w),('R',False,rne(x),rne(w))]:
            torch.backends.cuda.matmul.allow_tf32=flag
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as pr:
                y=F.linear(xx,ww,bb);torch.cuda.synchronize()
            pr.export_chrome_trace(tag+'.json')
            y=y.cpu().contiguous();delta=y.double()-ref
            print('RESULT ARM',tag,'flag',torch.backends.cuda.matmul.allow_tf32,'sha',finger(y),'rms_max',float(delta.square().mean().sqrt()),float(delta.abs().max()),'coords',y.flatten()[ids].tolist())
            print('RESULT PATH',tag,[(e.name,e.input_shapes,[k.name for k in e.kernels]) for e in pr.events() if e.name=='aten::addmm'])
        print('RESULT PASS common_diagnostic_only')
    raise Stop
m.train_epoch=first
try: m.fit(ds)
except Stop: pass
else: raise RuntimeError('first batch boundary missing')
PY
grep '^RESULT ' probe.log
)
