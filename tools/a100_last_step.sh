(
set -eu
d=$(mktemp -d /tmp/gru_time_split_XXXXXX); touch "$d/log"; echo "===== A100_COPY_BEGIN: GRU_TIME_SPLIT ====="; echo "output=$d"
trap 'rc=$?; grep "^probe " "$d/log" || :; if [ "$rc" != 0 ]; then tail -8 "$d/log"; fi; echo "exit=$rc"; echo "===== A100_COPY_END: GRU_TIME_SPLIT ====="' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
apps=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader); [ -z "$apps" ] || { echo "busy=$apps"; exit 2; }
cd /home/h60072769/qlib/examples
python3 -u - "$d" >"$d/log" 2>&1 <<'PY'
import sys,time,hashlib,copy,pickle,torch,numpy as np,pandas as pd,qlib
from pathlib import Path
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
out=Path(sys.argv[1]); root=Path('/tmp/gru_c_five_ekfydv9_'); p=root/'seeded.yaml'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
art,=(root/'run_1/mlruns').glob('*/cb4dce507ccb488b82b9fddedd94212f/artifacts')
fp,=Path('/tmp').glob('gru_rank02a_*/mlruns/*/5b99929f828c461abdd800180e07c172/artifacts/pred.pkl')
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; assert torch.backends.cudnn.enabled
cfg=YAML(typ='safe').load(p); qlib.init(**cfg['qlib_init']); ds=init_instance_by_config(cfg['task']['dataset'])
with (art/'params.pkl').open('rb') as f: model=pickle.load(f)
net=model.GRU_model.cuda().eval(); sd=net.rnn.state_dict(); torch.set_grad_enabled(False)
lo,hi=[torch.nn.GRU(n,64,batch_first=True).cuda().eval() for n in (20,64)]
for j,l in enumerate((lo,hi)): l.load_state_dict({k:sd[k.replace('_l0',f'_l{j}')] for k in l.state_dict()})
cell=torch.nn.GRUCell(64,64).cuda().double(); cell.load_state_dict({k:sd[k+'_l1'] for k in cell.state_dict()}); cpu=copy.deepcopy(cell).cpu()
view=ds.prepare('test',col_set=['feature','label'],data_key='infer'); view.config(fillna_type='ffill+bfill')
old=pd.read_pickle(art/'pred.pkl').iloc[:,0]; ref=pd.read_pickle(fp).iloc[:,0]; idx=view.get_index()
assert old.index.equals(idx) and ref.index.equals(idx) and ref.dtype==np.float64 and len(idx)==261207
stat=lambda z:[float(z.abs().max()),float(z.square().mean().sqrt())]
def candidate(x):
    u=lo(x)[0]; _,h=hi(u[:,:-1]); return net.fc_out(cell(u[:,-1].double(),h[0].double()).float()).flatten()
bs=model.batch_size
for start in (0,((len(idx)//2)//bs)*bs,((len(idx)-1)//bs)*bs):
    ids=np.arange(start,min(start+bs,len(idx))); x=torch.from_numpy(np.ascontiguousarray(view[ids][:,:,:-1])).cuda()
    full=net.rnn(x)[0]; u=lo(x)[0]; full_hi=hi(u)[0]; pre,h=hi(u[:,:-1]); last=hi(u[:,-1:],h)[0]
    local=cell(u[:,-1].double(),h[0].double()); oracle=cpu(u[:,-1].cpu().double(),h[0].cpu().double()).cuda()
    s0=net.fc_out(full[:,-1]).flatten(); s1=net.fc_out(last[:,0]).flatten(); s2=candidate(x)
    target=torch.from_numpy(ref.iloc[ids].to_numpy()).cuda(); saved=torch.from_numpy(old.iloc[ids].to_numpy()).cuda()
    print('probe',start,len(ids),'split layer/prefix/state/last',*[stat(z) for z in (full_hi-full,pre-full[:,:-1],h[0]-pre[:,-1],last[:,0]-full[:,-1])],'native_replay',stat(s0-saved),'local_native/device64',stat(last[:,0].double()-oracle),stat(local-oracle),'score_native/split/high',[stat(s.double()-target) for s in (s0,s1,s2)])
    assert torch.equal(s0,saved),'native replay mismatch'
    if start==0:
        for fn in (net,candidate,candidate,net):
            for _ in range(4): fn(x)
            torch.cuda.synchronize(); t=time.perf_counter()
            for _ in range(20): fn(x)
            torch.cuda.synchronize(); print('probe ms', 'native' if fn is net else 'candidate',50*(time.perf_counter()-t))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof: candidate(x); torch.cuda.synchronize()
        prof.export_chrome_trace(str(out/'candidate_trace.json'))
        print('probe CUDA kernels',sorted({e.name for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA})[:24])
PY
)
