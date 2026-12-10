(
echo '===== A100_COPY_BEGIN: GRU_D_DAILY_DEVICE ====='
card=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) || card=""
busy=$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader) || busy=unknown
[ -z "$busy" ] || card=""
log=$(mktemp /tmp/gru_daily_device_XXXXXX); echo "log=$log"
CUDA_VISIBLE_DEVICES="$card" python3 - 2>"$log" <<'PY'
from pathlib import Path
import numpy as np, pandas as pd, json, hashlib, os
t=Path('/tmp'); cdir=t/'gru_c_five_ekfydv9_'
def art(root,rid): p,=root.glob('mlruns/*/'+rid+'/artifacts'); return p
def sha(x): return hashlib.sha256(x).hexdigest()
base=art(cdir/'run_1','cb4dce507ccb488b82b9fddedd94212f')
s=pd.read_pickle(base/'sig_analysis/ric.pkl').sort_index()
assert len(s)==871 and s.index.is_unique
print('dates',sha('\n'.join(s.index.strftime('%Y-%m-%d')).encode()))
for key,pattern,m in [('C','gru_rank02a_*',.040890893843367145),('pilot','gru_d_fp64_*',.040891276032540586)]:
    for p in sorted(t.glob(pattern+'/daily.pkl')):
        r=pd.read_pickle(p).ric.sort_index()
        if r.index.equals(s.index) and r.notna().all() and abs(r.mean()-m)<1e-15: break
    else: raise RuntimeError('missing verified daily.pkl: '+key)
    changes=[[int(i),float(r.iloc[i])] for i in np.flatnonzero(r.values!=s.values)]
    print(key,sha(r.to_numpy(dtype='<f8').tobytes()),json.dumps(changes,separators=(',',':')),flush=True)
if not os.environ['CUDA_VISIBLE_DEVICES']: print('device_probe skipped: GPU 2 unavailable'); quit()
import torch, qlib, time
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
a=art(t/'gru_d_pilot_GVRcyQ/formal','9788da9dcfc1409fade7e3ee229ee553')
assert sha((a/'params.pkl').read_bytes())=='da81d03546798e1b00f9824d70c2a4b902b432f43a92badd88548198933053b6'
net=pd.read_pickle(a/'params.pkl').GRU_model.cuda().double().eval()
cfg=YAML(typ='safe').load(cdir/'seeded.yaml'); qlib.init(**cfg['qlib_init'])
v=init_instance_by_config(cfg['task']['dataset']).prepare('test',col_set=['feature','label'],data_key='infer')
v.config(fillna_type='ffill+bfill'); ids=np.linspace(0,len(v)-1,512,dtype=int)
ref=pd.read_pickle(p.parent/'pred64.pkl'); assert ref.index.equals(v.get_index()) and ref.score.dtype==np.float64
x=torch.from_numpy(np.ascontiguousarray(v[ids][:,:,:-1])).cuda().double()
def f(): return net.fc_out(net.rnn(x)[0][:,-1,:]).flatten()
with torch.inference_mode():
    f(); torch.cuda.synchronize(); tick=time.monotonic()
    for _ in range(5): y=f()
    torch.cuda.synchronize(); ms=(time.monotonic()-tick)*200
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof: f(); torch.cuda.synchronize()
assert y.is_cuda and y.dtype==torch.float64
print('device',torch.__version__,torch.backends.cudnn.version(),torch.cuda.get_device_name(),tuple(x.shape),'ms',ms,'max_abs',float(np.max(np.abs(y.cpu().numpy()-ref.score.iloc[ids].values))))
print('ops',[e.key for e in prof.key_averages() if 'cudnn' in e.key.lower() or e.key in ('aten::gru','aten::linear','aten::addmm')])
print('kernels',list(dict.fromkeys(e.name[:100] for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA))[:10])
PY
rc=$?; [ "$rc" -eq 0 ] || tail -6 "$log"; echo "exit=$rc"; echo '===== A100_COPY_END: GRU_D_DAILY_DEVICE ====='; exit "$rc"
)
