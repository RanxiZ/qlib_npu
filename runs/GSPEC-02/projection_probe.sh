(
set -euo pipefail
echo GRU_GSPEC02A_BEGIN
trap 'echo "GRU_GSPEC02A_END status=$?"' EXIT
cd /home/h60072769/qlib/examples
export CUDA_VISIBLE_DEVICES=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c PYTHONHASHSEED=20261123
test "$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
python3 - <<'PY'
import torch, json, hashlib, pandas as pd, numpy as np, qlib
from pathlib import Path
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from torch.nn.functional import linear
from torch.profiler import profile, ProfilerActivity, record_function
from torch.utils.data import DataLoader,Subset
R=Path('/tmp/gru_a100_five_135o7yej'); P,=R.glob('run_1/mlruns/*/b4d9ae54eb4143b99a5f6449f3f05260/artifacts')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((R/'seeded.yaml').read_bytes())=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
cfg=YAML(typ='safe').load(R/'seeded.yaml'); qlib.init(**cfg['qlib_init']); ds=init_instance_by_config(cfg['task']['dataset'])
v=ds.prepare('test',col_set=['feature','label'],data_key='infer'); v.config(fillna_type='ffill+bfill')
m=pd.read_pickle(P/'params.pkl'); n=m.GRU_model.cuda().eval(); A=pd.read_pickle(P/'pred.pkl').iloc[:,0]
assert sha(json.dumps({k:sha(p.detach().cpu().contiguous().numpy().tobytes()) for k,p in n.named_parameters()},sort_keys=True).encode())=='ca286d2fd8553af339837fd73359acf5336c1a035923857ceb625dac79d921cf'
assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32 and torch.backends.cudnn.enabled and m.batch_size==800
E,=[pd.read_pickle(f) for f in Path('/tmp').glob('gru_sseq04.*/E_pred.pkl') if 'RESULT E_metrics' in (f.parent/'run.log').read_text()]
assert A.index.equals(E.index) and A.index.equals(v.get_index()) and len(A)==261207
with torch.no_grad():
 for i in (0,260800):
    data=next(iter(DataLoader(Subset(v,range(i,min(i+800,len(v)))),batch_size=800,num_workers=m.n_jobs)))
    u=data[:,:,:-1].cuda().float(); assert np.array_equal(n(u).cpu().numpy().reshape(-1),A.iloc[i:i+len(u)])
    samples={}
    def proj(tag,x,w,b,keep):
        with record_function(tag): y=linear(x,w,b)
        if keep: samples[tag]=(x,w,b,y)
        return y
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        for j in range(2):
            wi,wh,bi,bh=[getattr(n.rnn,k+'_l'+str(j)) for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
            h=u.new_zeros(len(u),64); hs=[]
            for t,g in enumerate(proj(f'L{j}.input',u,wi,bi,True).unbind(1)):
                d,e,f=proj(f'L{j}.recurrent',h,wh,bh,t==1).chunk(3,1)
                a,b,c=g.chunk(3,1); z=(b+e).sigmoid(); h=(1-z)*(c+(a+d).sigmoid()*f).tanh()+z*h; hs.append(h)
            u=torch.stack(hs,1)
        y=n.fc_out(u[:,-1]).flatten(); torch.cuda.synchronize()
    assert np.array_equal(y.cpu().numpy(),E.iloc[i:i+len(y)]), 'archived E mismatch'
    kernels={k:set() for k in samples}
    for ev in prof.events():
        parent=ev
        while parent and parent.name not in kernels: parent=parent.cpu_parent
        if parent: kernels[parent.name].update(z.name for z in ev.kernels)
    for k,(x,w,b,y) in samples.items():
        ref=linear(x.double(),w.double(),b.double()); delta=y.double()-ref
        print('PROJ',i,k,list(x.shape),list(x.stride()),str(x.dtype),str(y.dtype),sorted(kernels[k]) or 'UNKNOWN',float(delta.square().mean().sqrt()),float(delta.abs().max()))
PY
)
