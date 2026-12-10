(
set -eu
echo ALSTM_MSPEC05A_BEGIN
trap 'rc=$?; case $rc in 0) c=A;; 42) c=B;; *) c=C;; esac; echo "CLASS $c"; echo "ALSTM_MSPEC05A_END status=$rc"' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 PYTHONHASHSEED=0
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES" || { echo "GPU 2 identity failure"; exit 1; }
cd "$(mktemp -d /tmp/alstm_gate.XXXXXX)"
/usr/bin/python -u - >gate.log 2>&1 <<'PY' || { rc=$?; grep -E '^(GATE|MSPEC IDENTITY|FAIL)' gate.log || true; tail -5 gate.log; exit "$rc"; }
import ast,hashlib,pandas as pd
from pathlib import Path
runs=[p.parent for p in Path('/tmp').glob('alstm_mspec02.*/diagnosis.py') if (p.parent/'E_pred.pkl').exists() and 'MSPEC DONE 261207 871' in (p.parent/'run.log').read_text()]
assert runs,'missing completed E run'
def identity(r):
    tree=ast.parse((r/'diagnosis.py').read_text())
    pred=pd.read_pickle(r/'E_pred.pkl')
    return ast.dump(tree),pred
runs.sort()
tree,pred=identity(runs[0])
for r in runs[1:]:
    other,q=identity(r)
    assert other==tree and pred.equals(q),('conflicting archived E source or predictions',r)
print('MSPEC IDENTITY E_ARCHIVE',runs[0],len(runs),'verified')
src=ast.parse((runs[0]/'diagnosis.py').read_text())
stop=next(i for i,n in enumerate(src.body) if isinstance(n,ast.For) and ast.unparse(n.target)=='j' and '260800' in ast.unparse(n.iter))
dec=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='decomposed')
exec(compile(ast.Module(src.body[:stop]+[dec],[]),'frozen_E_setup','exec'))
E=align(pd.read_pickle(runs[0]/'E_pred.pkl').iloc[:,0])
def single(i):
    m=torch.nn.GRU(64,64,batch_first=True).cuda().eval()
    m.load_state_dict({k:getattr(g,k.replace('_l0',f'_l{i}')) for k in m.state_dict()})
    m.flatten_parameters()
    return m
l0,l1=single(0),single(1)
taps={}
for name,m in [('input',g),('hidden',net.att_net)]:
    m.register_forward_pre_hook(lambda _,args,k=name:taps.update({k:args[0].detach().clone()}))
native=g.forward
assert type(g) is torch.nn.GRU and native.__self__ is g and native.__func__ is torch.nn.GRU.forward
assert fp=='b584dc693d233f1832fe420e0d2f112988629f89d2aefeaf6f79a66e045adf4a'
def split(z):
    u,h0=l0(z)
    v,h1=l1(u)
    return v,torch.cat((h0,h1),dim=0)
def run(fn,profile=False):
    taps.clear()
    g.forward=fn
    if profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as pr:
            y=batch(j)
        count=sum(e.count for e in pr.key_averages() if e.key=='aten::_cudnn_rnn')
    else: y=batch(j); count=None
    assert set(taps)=={'input','hidden'}
    for t in taps.values():
        assert t.is_cuda and t.dtype==torch.float32 and tuple(t.shape)==(n,20,64)
    assert y.shape==(n,) and np.isfinite(y).all()
    return y,taps['hidden'],count
def exact(k,x,y):
    x,y=map(torch.as_tensor,(x,y))
    if not torch.equal(x,y):
        print('FAIL B',j,k,'different',int((x!=y).sum()),'max_abs',float((x-y).abs().max()),'native/split aten::_cudnn_rnn',na,ns)
        raise SystemExit(42)
with torch.no_grad():
    for j,n in ((0,800),(800,800),(130400,800),(260800,407)):
        assert len(idx[j:j+n])==n
        a,h,na=run(native,True)
        assert na==1 and np.array_equal(a,A.iloc[j:j+n]),('native replay/dispatch',j,na)
        b,hs,ns=run(split,True)
        assert ns==2,('split dispatch',j,ns)
        exact('top_hidden',hs,h)
        exact('prediction',b,a)
        e,_,_=run(decomposed)
        assert np.array_equal(e,E.iloc[j:j+n]),('E replay',j)
        print('GATE',j,n,'A split_hidden split_score E exact; cudnn_calls',na,ns)
assert fingerprint()==fp and torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
print('GATE PASS')
PY
test "$(grep -c '^GATE [0-9]' gate.log)" = 4 && grep -qx 'GATE PASS' gate.log || { echo "Incomplete gate receipt"; exit 1; }
grep -E '^GATE|^MSPEC IDENTITY' gate.log
)
