(
set -eu
echo ALSTM_MSPEC15_BEGIN
trap 'echo "ALSTM_MSPEC15_END status=$?"' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 PYTHONHASHSEED=0
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
cd "$(mktemp -d /tmp/alstm15.XXXXXX)"
/usr/bin/python -u - >probe.log 2>&1 <<'PY' || { tail -12 probe.log; exit 1; }
import ast
from pathlib import Path
src=ast.parse(Path('/tmp/alstm_mspec02.VFKHuR/diagnosis.py').read_text())
cut=next(i for i,n in enumerate(src.body) if isinstance(n,ast.For) and ast.unparse(n.target)=='j' and '260800' in ast.unparse(n.iter))
dec=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='decomposed')
exec(compile(ast.Module(src.body[:cut]+[dec],[]),'frozen_setup','exec'))
assert fp=='b584dc693d233f1832fe420e0d2f112988629f89d2aefeaf6f79a66e045adf4a'
code=ast.unparse(dec)
assert code.count('range(2)')==1
exec(code.replace('decomposed(x)','one(x, i)').replace('range(2)','(i,)'))
layers=[]
for i in range(2):
    m=torch.nn.GRU(64,64,batch_first=True).cuda().eval()
    m.load_state_dict({k:getattr(g,k.replace('_l0',f'_l{i}')) for k in m.state_dict()})
    m.flatten_parameters(); layers.append(m)
with torch.no_grad():
    raw=torch.from_numpy(np.ascontiguousarray(v[np.arange(800)]))
    x=net.net(raw[:,:,:-1].cuda().float())
    whole=g(x)[0]; h=layers[0](x)[0]; target=layers[1](h)[0]
    assert torch.equal(whole,target)
    baseline=net.fc_out(torch.cat((whole[:,-1],(whole*net.att_net(whole)).sum(1)),1)).flatten()
    assert np.array_equal(baseline.cpu().numpy(),A.iloc[:800].values)
    print('IDENTITY',sha(h.cpu().contiguous().numpy().tobytes()),sha(g.weight_ih_l1.cpu().contiguous().numpy().tobytes()),list(h.shape))
    for tag,fn in [('native',lambda z:layers[1](z)[0]),('decomposed',lambda z:one(z,1)[0])]:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as pr:
            out=fn(h); torch.cuda.synchronize()
        pr.export_chrome_trace(tag+'.json')
        delta=out.double()-target.double()
        print('L1',tag,'RMS_MAX',float(delta.square().mean().sqrt()),float(delta.abs().max()),'output_sha',sha(out.cpu().contiguous().numpy().tobytes()))
        print('PATH',tag,[(e.name,e.input_shapes,[k.name for k in e.kernels]) for e in pr.events() if e.name in ('aten::addmm','aten::_cudnn_rnn')])
    assert fingerprint()==fp and torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    print('PASS same_L1_input_no_update')
PY
grep -E '^(MSPEC IDENTITY|IDENTITY|L1|PATH|PASS)' probe.log
)
