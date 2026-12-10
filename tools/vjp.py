import sys,os,json,hashlib,copy
from pathlib import Path
import numpy as np,torch,qlib
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
npu=os.environ.get("SIDE")=="npu"
if npu:
    import torch_npu
    torch.npu.matmul.allow_hf32=False
else:
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    assert torch.backends.cudnn.enabled
cfg=YAML(typ="safe").load(Path(sys.argv[1])); qlib.init(**cfg["qlib_init"])
m=init_instance_by_config(cfg["task"]["model"]); ds=init_instance_by_config(cfg["task"]["dataset"])
net=m.GRU_model; cpu=copy.deepcopy(net).cpu().double();torch.set_num_threads(1)
sha=lambda t:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def inspect(loader):
    for i,(data,w) in enumerate(loader):
        if i not in (0,307,613): continue
        x=data[:,:,:-1].float().contiguous(); y=data[:,-1,-1]; mask=~torch.isnan(y)
        z=x.double().requires_grad_(); ref=cpu.fc_out(cpu.rnn(z)[0][:,-1,:]).reshape(-1)
        loss=(w.double()[mask]*(ref[mask]-y.double()[mask]).square()).mean()
        g=torch.autograd.grad(loss,ref,retain_graph=True)[0].float()
        out=net(x.to(m.device)).reshape(-1)
        native=m.loss_fn(out,y.to(m.device),w.to(m.device))
        upstream=torch.autograd.grad(native,out,retain_graph=True)[0]
        gr=torch.autograd.grad(ref,list(cpu.parameters()),g.double())
        gn=torch.autograd.grad(out,list(net.parameters()),g.to(m.device))
        err=lambda a,b:float((a.detach().cpu().double()-b.detach().cpu().double()).abs().max())
        print("probe",i,json.dumps(dict(x=sha(x),y=sha(y),w=sha(w),g=sha(g),forward=err(out,ref),upstream=err(upstream,g),vjp={k:err(a,b) for (k,_),a,b in zip(net.named_parameters(),gn,gr)})),flush=True)
        if i==613: raise StopIteration
m.train_epoch=inspect
try: m.fit(ds)
except StopIteration: pass
else: raise RuntimeError("probe did not finish")
