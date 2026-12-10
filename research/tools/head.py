import os,sys,copy,random,time,json,hashlib,inspect,shutil,importlib.util,shlex,statistics
from pathlib import Path
import numpy as np,torch,qlib
from qlib.cli import run as cli
from qlib.utils import init_instance_by_config as make
from qlib.data.dataset.handler import DataHandlerLP as H
def report(*v): print('R',*v,flush=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def file(p): return [str(Path(p).resolve()),sha(Path(p).read_bytes())]
def digest(t): return [str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())]
gpu=os.environ['ALSTM_SIDE']=='A100'; mode=os.environ['MODE']; seed=20261123
if not gpu: import torch_npu
api=torch.cuda if gpu else torch.npu; qr=Path(shutil.which('qrun')); entry=qr.read_text(); cfg=Path('benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml'); c=cli.YAML(typ='safe',pure=True).load(cli.render_template(str(cfg))); assert not c.get('BASE_CONFIG_PATH'); mc=copy.deepcopy(c['task']['model']); mod=__import__(mc['module_path'],fromlist=['ALSTM']); rr=getattr(mod,'rnn_forward',None)
lr=mc['kwargs']['lr']; report('effective_lr',repr(lr),type(lr).__name__); assert type(lr) is float and lr==0.001
report('identity',mode,sys.executable,file(qr),file(cli.__file__),file(qlib.__file__),file(mod.__file__),file(inspect.getfile(rr)) if rr else 'no rnn_forward binding',file(cfg))
if gpu:
    sb=shlex.split(entry.splitlines()[0][2:]); assert 'qlib.cli.run' in entry and Path(shutil.which(sb[-1]) or sb[-1]).resolve()==Path(sys.executable).resolve(),entry[:320]
    assert 'A100' in api.get_device_name(0)
assert mod.__name__=='qlib.contrib.model.pytorch_alstm_ts' and mc['class']=='ALSTM'
base=Path(mod.__file__).resolve().parents[3]; ref=Path.cwd().parent/'qlib/contrib/model/pytorch_alstm_ts.py'; report('checkout_model',file(ref) if ref.exists() else None,'loaded_root',base)
if gpu:
    assert ref.is_file() and file(ref)[1]==file(mod.__file__)[1], 'checkout/import mismatch: review both hashes before attribution'
    if rr: assert file(ref.with_name(Path(inspect.getfile(rr)).name))[1]==file(inspect.getfile(rr))[1]
print('effective_config',c); provider=Path(c['qlib_init']['provider_uri']).expanduser().resolve(); report('provider',provider,[file(provider/p)[1] for p in ('calendars/day.txt','instruments/csi300.txt')])
def flags(): return (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32) if gpu else (api.matmul.allow_hf32,api.conv.allow_hf32)
if mode=='B':
    if gpu: torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    else: api.matmul.allow_hf32=False
def phase(s):
    f=flags(); report('phase',s,f); assert mode=='A' or (not f[0] and (not gpu or not f[1]))
report('runtime',torch.__version__,torch.version.cuda,torch.backends.cudnn.version(),api.get_device_name(0),{k:os.getenv(k) for k in ('NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')})
qlib.init(**c['qlib_init']); ds=make(c['task']['dataset']); d=ds.prepare('train',col_set=['feature','label'],data_key=H.DK_L); d.config(fillna_type='ffill+bfill')
ids=np.linspace(0,len(d)-1,800,dtype=int); raw=np.stack([d[int(i)] for i in ids]); x=torch.from_numpy(raw[:,:,:-1].copy()).float(); y=torch.from_numpy(raw[:,-1,-1].copy()); w=torch.ones(800,dtype=torch.float64)
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); api.manual_seed_all(seed); mc['kwargs'].update(seed=seed,GPU=0 if gpu else 'npu:0'); m=make(mc); net=m.ALSTM_model; dev=next(net.parameters()).device
assert dev.type==('cuda' if gpu else 'npu') and isinstance(net.rnn,torch.nn.GRU) and isinstance(m.train_optimizer,torch.optim.Adam) and not m.train_optimizer.state
parts={k:{n:digest(v) for n,v in items} for k,items in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}; print('state_manifest',parts)
report('fingerprints',sha(json.dumps(parts,sort_keys=True).encode()),digest(x),digest(y),digest(w),sha(json.dumps([[str(a),str(b)] for a,b in d.get_index()[ids]]).encode()))
import pickle
torch.set_num_threads(1)
torch.backends.mkldnn.enabled=False
class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            return lambda b:torch.load(__import__('io').BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(module,name)
old=Path('/tmp/alstm_B02.xYRRX7' if gpu else '/tmp/alstm_B02.V6q2U7')
rid='f83ed174bff7472e940e4a321b2b05ae' if gpu else 'a4138b480c914bb08f14e380b2124d23'
ck,=old.glob('mlruns/*/'+rid+'/artifacts/params.pkl')
with ck.open('rb') as f: trained=Reader(f).load().ALSTM_model.state_dict()
report('checkpoint',rid,file(ck))
def capture(layer,inputs,out):
    h=inputs[0]; h.retain_grad();out.retain_grad();layer.saved=(h,out)
def cpu(t):return t.detach().cpu().double()
def stats(t):
    a=t.flatten().numpy();return dict(max=float(np.abs(a).max()),mean=float(np.abs(a).mean()),q=np.quantile(abs(a),[.5,.9,.99]).tolist(),signed=float(a.mean()))
for state in ('initial','best'):
    if state=='best': net.load_state_dict(trained)
    ref=copy.deepcopy(net).cpu().double(); hooks=[l.fc_out.register_forward_hook(capture) for l in (ref,net)]
    for batch,ii in enumerate((ids,np.arange(800),np.arange(307*800,308*800))):
        raw=d[ii]; X=torch.tensor(raw[:,:,:-1].copy()).float(); Y=torch.tensor(raw[:,-1,-1].copy()); W=torch.ones_like(Y,dtype=torch.double)
        net.zero_grad();ref.zero_grad(); p=ref(X.double()); q=net(X.to(dev)); m.loss_fn(p,Y,W).backward();m.loss_fn(q,Y.to(dev),W.to(dev)).backward()
        h,g=net.fc_out.saved; hr,gr=ref.fc_out.saved; u=cpu(g.grad); ur=cpu(gr.grad); H=cpu(h); R=cpu(hr)
        fixed=u.T@H; base=ur.T@R; actual=cpu(net.fc_out.weight.grad); other=cpu((g.grad*h.detach()).sum(0)).reshape_as(fixed)
        weight=cpu(net.fc_out.weight); hidden=ur.T@(H-R); upstream=(u-ur).T@H; red=actual-fixed
        terms=dict(last=H[:,:64]-R[:,:64],attention=H[:,64:]-R[:,64:],output=cpu(q)-cpu(p),linear=cpu(q).reshape(-1,1)-(H@weight.T+cpu(net.fc_out.bias)),hidden=hidden,upstream=upstream,reduction=red,candidate=other-fixed,total=actual-base,closure=actual-base-hidden-upstream-red,input_grad=cpu(h.grad)-u@weight,bias=cpu(net.fc_out.bias.grad)-u.sum(0))
        record=dict(state=state,batch=batch,ref_hash=digest(p)[2],input_hash=digest(X)[2],stats={k:stats(t) for k,t in terms.items()})
        print('HEAD',json.dumps(record),flush=True)
        np.savez(os.environ['OUT']+f'/{state}_{batch}.npz',pred64=cpu(p).numpy(),**{k:t.numpy() for k,t in terms.items()})
        del net.fc_out.saved,ref.fc_out.saved
    for hook in hooks:hook.remove()
