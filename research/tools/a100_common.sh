(
echo '===== A100_COPY_BEGIN: ALSTM_P2_COMMON ====='
trap 'echo "===== A100_COPY_END: ALSTM_P2_COMMON ====="' EXIT
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -u -c '
from pathlib import Path
import hashlib,json,shutil,sys,random,os
import numpy as np,torch,qlib
from qlib.cli import run as cli
from qlib.utils import init_instance_by_config as make
from qlib.contrib.model import pytorch_alstm_ts as mod
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path("/home/h60072769/qlib"); out=root.parent/"alstm_phase2_evidence";out.mkdir(exist_ok=True)
cfg=root/"examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml"
assert sha(cfg.read_bytes())=="c3f1bb33dde95bc5e62e61d8ca37574ba75fdaa2900b8ab1b1690275abb81764"
assert sha(Path(mod.__file__).read_bytes())=="74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362"
rid="f83ed174bff7472e940e4a321b2b05ae"; src,=Path("/tmp/alstm_B02.xYRRX7").glob("mlruns/*/"+rid+"/artifacts/params.pkl")
dst=out/(rid+"-params.pkl"); h=sha(src.read_bytes())
if not dst.exists(): shutil.copyfile(src,dst)
assert sha(dst.read_bytes())==h
torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
c=cli.YAML(typ="safe",pure=True).load(cli.render_template(str(cfg)));qlib.init(**c["qlib_init"])
v=make(c["task"]["dataset"]).prepare("train",col_set=["feature","label"],data_key="learn");v.config(fillna_type="ffill+bfill")
seed=20261123;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
mc=c["task"]["model"];mc["kwargs"].update(GPU=-1,seed=seed,lr=float(mc["kwargs"]["lr"]))
net=make(mc).ALSTM_model.cpu().eval()
def digest(t):return [str(t.dtype),list(t.shape),sha(t.detach().contiguous().numpy().tobytes())]
parts={k:{n:digest(t) for n,t in items} for k,items in [("parameters",net.named_parameters()),("buffers",net.named_buffers())]}
init=sha(json.dumps(parts,sort_keys=True).encode());assert init=="2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3"
print("checkpoint",rid,h,"initial",init,"env",sys.version.split()[0],torch.__version__,os.uname().machine)
net.double()
for j,ids in enumerate((np.linspace(0,len(v)-1,800,dtype=int),np.arange(800),np.arange(307*800,308*800))):
    raw=v[ids];x=torch.tensor(raw[:,:,:-1].copy()).float();y=torch.tensor(raw[:,-1,-1].copy())
    with torch.no_grad(): p=net(x.double());split=torch.cat([net(t.double()) for t in x.split(173)])
    print("panel",j,"x/y/index",digest(x)[2],digest(y)[2],sha(json.dumps([[str(a),str(b)] for a,b in v.get_index()[ids]]).encode()),"prediction",digest(p)[2],"split_max",float((p-split).abs().max()),"first8",p[:8].tolist())
    np.save(out/f"common_{j}.npy",p.numpy())
'
)
