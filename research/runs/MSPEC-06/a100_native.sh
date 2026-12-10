(
set -eu
echo ALSTM_MSPEC06A_BEGIN
trap 'echo "ALSTM_MSPEC06A_END status=$?"' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 PYTHONHASHSEED=0
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
cd "$(mktemp -d /tmp/alstm06.XXXXXX)"
/usr/bin/python -u - >probe.log 2>&1 <<'PY' || { tail -12 probe.log; exit 1; }
import ast,collections
from pathlib import Path
src=ast.parse(Path('/tmp/alstm_mspec02.VFKHuR/diagnosis.py').read_text())
cut=next(i for i,n in enumerate(src.body) if isinstance(n,ast.For) and ast.unparse(n.target)=='j' and '260800' in ast.unparse(n.iter))
exec(compile(ast.Module(src.body[:cut],[]),'frozen_setup','exec'))
assert fp=='b584dc693d233f1832fe420e0d2f112988629f89d2aefeaf6f79a66e045adf4a'
paths=sorted(Path('/tmp').glob('alstm_panel.*/valid_pair.pt'))
assert paths
ds=init_instance_by_config(cfg['task']['dataset'])
v=ds.prepare('valid',col_set=['feature','label'],data_key='infer'); v.config(fillna_type='ffill+bfill')
ix=v.get_index(); j=(len(ix)//800//2)*800
ids=[ix.get_loc((pd.Timestamp('2015-02-13'),k))-j for k in ('SH601618','SH601628')]
assert all(0<=i<800 for i in ids)
m=torch.nn.GRU(64,64,batch_first=True).cuda().eval()
m.load_state_dict({k:getattr(g,k) for k in m.state_dict()});m.flatten_parameters()
with torch.no_grad():
    raw=torch.from_numpy(np.ascontiguousarray(v[np.arange(j,j+800)]))
    x=net.net(raw[:,:,:-1].cuda().float()); assert x.shape==(800,20,64)
    h=m(x)[0];torch.cuda.synchronize()
    for p in paths:
        rows=torch.load(p,map_location='cpu',weights_only=True)
        assert all(torch.equal(h[i].cpu(),r['A']['L0']) for i,r in zip(ids,rows)) and len(rows)==2
    print('INPUT_SHA',sha(x.cpu().contiguous().numpy().tobytes()),'L0_SHA',sha(h.cpu().contiguous().numpy().tobytes()))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as pr:
        measured=m(x)[0];torch.cuda.synchronize()
    assert torch.equal(h,measured) and fingerprint()==fp
    pr.export_chrome_trace('native_l0.json')
    events=json.loads(Path('native_l0.json').read_text())['traceEvents']
    kernels=collections.Counter(e['name'] for e in events if e.get('cat')=='kernel')
    assert kernels and any(e.key=='aten::_cudnn_rnn' for e in pr.key_averages())
    for name,count in kernels.items(): print('KERNEL',count,name)
    print('PASS',j,ids,'native_only','trace',Path.cwd())
PY
grep -E '^(MSPEC IDENTITY|INPUT_SHA|KERNEL|PASS)' probe.log
)
