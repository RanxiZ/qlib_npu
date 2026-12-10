(
set -eu
echo ALSTM_MSPEC10_BEGIN
trap 'echo "ALSTM_MSPEC10_END status=$?"' EXIT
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
    observed={}
    for arm in ('N','E'):
        net=copy.deepcopy(original).train(); g=net.rnn; saved={}
        def tap(t,k):
            t.retain_grad(); saved[k]=t; return t
        def decomp(z):
            hs=[]
            for i in range(2):
                wi,wh,bi,bh=[getattr(g,f'{k}_l{i}') for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
                if i==0:
                    with record_function('ALSTM_L0_INPUT'): gates=tap(F.linear(z,wi,bi),'Y')
                else: gates=F.linear(z,wi,bi)
                h=z.new_zeros(len(z),64); seq=[]
                for u in gates.unbind(1):
                    ir,iz,inn=u.chunk(3,1); hr,hz,hn=F.linear(h,wh,bh).chunk(3,1)
                    r=torch.sigmoid(ir+hr); a=torch.sigmoid(iz+hz)
                    h=(1-a)*torch.tanh(inn+r*hn)+a*h; seq.append(h)
                z=torch.stack(seq,1); hs.append(h)
            return z,torch.stack(hs)
        def keep_input(_,args):
            tap(args[0],'X')
        g.register_forward_pre_hook(keep_input)
        if arm=='E': g.forward=decomp
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as pr:
            loss=m.loss_fn(net(x),y,weight); loss.backward(); torch.cuda.synchronize()
        assert len(list(net.parameters()))==15 and all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
        X=saved['X']; wi=g.weight_ih_l0; bi=g.bias_ih_l0
        dx,dw,db=X.grad,wi.grad,bi.grad
        assert X.shape==dx.shape==(800,20,64) and wi.shape==dw.shape==(192,64) and db.shape==(192,)
        observed[arm]=[v.detach().cpu().clone() for v in (X,dx,dw,db)]
        print('RESULT',arm,'loss',float(loss.detach()),'X_dX_dW_db',*[finger(v) for v in observed[arm]])
        if arm=='N': assert any(e.key=='aten::_cudnn_rnn_backward' for e in pr.key_averages())
        pr.export_chrome_trace(arm+'_trace.json')
        torch.save({k:v.detach().cpu() for k,v in dict(X=X,W=wi,dX=dx,dW=dw,db=db,**({'G':saved['Y'].grad} if arm=='E' else {})).items()},arm+'_local.pt')
        if arm=='E':
            G=saved['Y'].grad.detach().cpu().double().reshape(-1,192); Z=X.detach().cpu().double().reshape(-1,64); W=wi.detach().cpu().double()
            assert G.shape==(16000,192) and torch.isfinite(G).all()
            for k,t,ref in [('dX',dx.reshape(-1,64),G@W),('dW',dw,G.T@Z),('db',db,G.sum(0))]:
                delta=t.detach().cpu().double()-ref
                print('RESULT SAME_OPERANDS',k,'RMS',float(delta.square().mean().sqrt()),'MAX',float(delta.abs().max()))
            for e in pr.events():
                shapes={tuple(s) for s in e.input_shapes if isinstance(s,list)}
                if e.name in ('aten::mm','aten::sum','aten::addmm') and (16000,192) in shapes or e.name=='aten::addmm' and (16000,64) in shapes:
                    print('RESULT DISPATCH_E',e.name,e.input_shapes,[k.name for k in e.kernels])
    assert torch.equal(observed['N'][0],observed['E'][0])
    print('RESULT EFFECTIVE_N_E_RMS',[float((a.double()-b.double()).square().mean().sqrt()) for a,b in zip(observed['N'][1:],observed['E'][1:])])
    print('RESULT PASS first_batch_only')
    raise Stop
m.train_epoch=first
try: m.fit(ds)
except Stop: pass
else: raise RuntimeError('first batch boundary missing')
PY
grep '^RESULT ' probe.log
)
