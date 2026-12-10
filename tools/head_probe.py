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
        for step in (0,2456):
            sd=torch.load(Path(sys.argv[2])/f"before_{step}.pt",map_location="cpu",weights_only=True)
            weights={k:t[0] for k,t in sd.items()}; net.load_state_dict(weights); cpu.load_state_dict(weights)
            with torch.no_grad():
                hh=cpu.rnn(x.double())[0][:,-1,:]; ref=cpu.fc_out(hh).flatten()
                g=torch.zeros_like(ref); g[mask]=2*w[mask].double()*(ref[mask]-y[mask].double())/mask.sum(); g=g.float()
            box=[]; hook=net.fc_out.register_forward_pre_hook(lambda _,args:box.append(args[0].detach()))
            try: out=net(x.to(m.device)).flatten()
            finally: hook.remove()
            actual=torch.autograd.grad(out,net.fc_out.weight,g.to(m.device))[0].detach().cpu().double()
            h=box[0].cpu().double(); u=g.double().reshape(1,-1)
            exact=u@hh; hidden=u@(h-hh); reduce=actual-u@h
            k=int((actual-exact).abs().argmax()); stat=lambda t:float(t.abs().max())
            print("head",i,step,json.dumps(dict(x=sha(x),g=sha(g),hidden=stat(hidden),reduce=stat(reduce),total=stat(actual-exact),reference=stat(exact),index=k,signed=[float(t.flatten()[k]) for t in (hidden,reduce,actual-exact)],closure=stat(hidden+reduce-(actual-exact)))),flush=True)
        if i==613: raise StopIteration
m.train_epoch=inspect
try: m.fit(ds)
except StopIteration: pass
else: raise RuntimeError("probe did not finish")
