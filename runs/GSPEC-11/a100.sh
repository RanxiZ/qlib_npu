(
set -euo pipefail
echo GRU_GSPEC11_BEGIN
trap 'echo "GRU_GSPEC11_END status=$?"' EXIT
cd /home/h60072769/qlib/examples
export CUDA_VISIBLE_DEVICES=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c PYTHONHASHSEED=20261123
test "$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
out=$(mktemp -d /tmp/gru_gspec11.XXXXXX); echo "local=$out"
python3 -u - "$out" >"$out/log" 2>&1 <<'PY' || { tail -16 "$out/log"; exit 1; }
import sys,hashlib,ctypes,copy,json,torch,qlib,numpy as np
from pathlib import Path
from torch.nn.functional import linear
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
out=Path(sys.argv[1]); cfg=Path('/tmp/gru_a100_five_135o7yej/seeded.yaml')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(cfg.read_bytes())=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
c=YAML(typ='safe').load(cfg);qlib.init(**c['qlib_init']);m=init_instance_by_config(c['task']['model']);ds=init_instance_by_config(c['task']['dataset'])
assert torch.backends.cudnn.enabled and torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32
lib=ctypes.CDLL(None);fma=lib.fmaf;fma.argtypes=[ctypes.c_float]*3;fma.restype=ctypes.c_float
def metrics(x,y):
    d=x.double()-y.double()
    return [float(d.square().mean().sqrt()),float(d.abs().max()),int((x!=y).sum())]
def update(n,z,h,kind):
    if kind=='A': return (1-z)*n+z*h
    if kind=='B': return n+z*(h-n)
    return torch.addcmul(n,z,h-n)
class Done(Exception):pass
def first(loader):
    net=m.GRU_model.eval();state=net.state_dict()
    assert sha(b''.join(k.encode()+bytes(1)+v.detach().cpu().numpy().tobytes() for k,v in state.items()))=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
    data,_=next(iter(loader)); x=data[:,:,:-1].float().to(m.device)
    assert sha(x.cpu().contiguous().numpy().tobytes())=='598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
    print('RESULT environment',torch.__version__,torch.version.cuda,torch.backends.cudnn.version(),torch.cuda.get_device_name())
    wi,wh,bi,bh=[getattr(net.rnn,k+'_l0') for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    ig=linear(x[:,0],wi);h=x.new_zeros(800,64)
    # A nonzero second-step previous state gives a discriminating real cell witness.
    h,_=torch.ops.aten._thnn_fused_gru_cell(ig,linear(h,wh),h,bi,bh)
    ig,hg=linear(x[:,1],wi),linear(h,wh)
    actual,ws=torch.ops.aten._thnn_fused_gru_cell(ig,hg,h,bi,bh)
    assert ws.shape==(800,320),('workspace shape',ws.shape)
    r,z,n,previous,hidden_n=ws.chunk(5,1)
    # Verify the installed workspace fields against this call, not only source layout.
    gi,gh=(ig+bi).chunk(3,1),(hg+bh).chunk(3,1)
    assert torch.allclose(r,(gi[0]+gh[0]).sigmoid(),atol=2e-7,rtol=2e-6)
    assert torch.allclose(z,(gi[1]+gh[1]).sigmoid(),atol=2e-7,rtol=2e-6)
    assert torch.allclose(n,(gi[2]+r*gh[2]).tanh(),atol=2e-7,rtol=2e-6)
    # Remaining workspace fields vary by implementation; preserve without guessing.
    torch.save(dict(ig=ig,hg=hg,h=h,ws=ws,actual=actual),out/'cell.pt')
    diff=(h-n).cpu().numpy();nn=n.cpu().numpy();zz=z.cpu().numpy()
    exact=torch.from_numpy(np.array([fma(float(a),float(b),float(c)) for a,b,c in zip(zz.ravel(),diff.ravel(),nn.ravel())],dtype=np.float32).reshape(nn.shape)).to(h.device)
    candidates={k:update(n,z,h,k) for k in ('A','B','C')}
    print('RESULT workspace',list(ws.shape),'r/z/n verified')
    print('RESULT cell',json.dumps({k:metrics(v,actual) for k,v in candidates.items()}))
    print('RESULT fmaf',metrics(exact,actual),'addcmul_vs_fmaf',metrics(candidates['C'],exact))
    chosen='C' if torch.equal(candidates['C'],exact) and torch.equal(exact,actual) else 'B' if torch.equal(candidates['B'],actual) else None
    if chosen is None:
        print('RESULT decision','No verified writeback; stop');raise Done
    v=ds.prepare('valid',col_set=['feature','label'],data_key='infer');v.config(fillna_type='ffill+bfill')
    idx=v.get_index();dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
    ids=[i for j in np.linspace(0,len(days)-1,8,dtype=int) for i in sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32]]
    panel=torch.from_numpy(np.ascontiguousarray(v[np.array(ids)][:,:,:-1]))
    assert sha(panel.numpy().tobytes())=='713724cb84eb1328034c2314f73007e2dd5ccbf60428b1f7cebb4f0f5be6da3f'
    for tag,xx in [('train',x),('valid',panel.to(m.device))]:
        native,_=net.rnn(xx);ref=net.fc_out(native[:,-1]).flatten(); outputs={}
        for kind in ('A',chosen):
            u=xx
            for j in range(2):
                wi,wh,bi,bh=[getattr(net.rnn,k+'_l'+str(j)) for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
                hh=u.new_zeros(len(u),64);states=[]
                for g in linear(u,wi,bi).unbind(1):
                    a,b,c0=g.chunk(3,1);d,e,f=linear(hh,wh,bh).chunk(3,1)
                    z=(b+e).sigmoid();nn=(c0+(a+d).sigmoid()*f).tanh()
                    hh=update(nn,z,hh,kind);states.append(hh)
                u=torch.stack(states,1)
            pred=net.fc_out(u[:,-1]).flatten();outputs[kind]=pred
            pair=(pred-ref).reshape(-1,32);gaps=pair[:,1:]-pair[:,:-1]
            print('RESULT sequence',tag,kind,metrics(u,native),metrics(u[:,-1],native[:,-1]),metrics(pred,ref),'adjacent32_RMS',float(gaps.double().square().mean().sqrt()))
        torch.save(outputs,out/(tag+'.pt'))
    print('RESULT chosen',chosen);raise Done
m.train_epoch=first
try:
    with torch.no_grad():m.fit(ds)
except Done:pass
else:raise RuntimeError('hook missing')
PY
grep '^RESULT ' "$out/log"
)
