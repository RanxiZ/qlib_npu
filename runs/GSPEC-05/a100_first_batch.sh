(
set -euo pipefail
echo GRU_GSPEC05_BEGIN
trap 'echo "GRU_GSPEC05_END status=$?"' EXIT
cd /home/h60072769/qlib/examples
export CUDA_VISIBLE_DEVICES=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c PYTHONHASHSEED=20261123
test "$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
out=$(mktemp -d /tmp/gru_gspec05.XXXXXX)
echo "local=$out"
python3 -u - "$out" >"$out/run.log" 2>&1 <<'PY' || { tail -16 "$out/run.log"; exit 1; }
import sys, copy, hashlib, inspect, json, torch, qlib
from pathlib import Path
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from torch.nn.functional import linear
from torch.profiler import profile, ProfilerActivity, record_function
out=Path(sys.argv[1]); cfg=Path('/tmp/gru_a100_five_135o7yej/seeded.yaml')
sha=lambda b:hashlib.sha256(b).hexdigest()
finger=lambda t:sha(t.detach().cpu().contiguous().numpy().tobytes())
assert sha(cfg.read_bytes())=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
c=YAML(typ='safe').load(cfg); qlib.init(**c['qlib_init']); m=init_instance_by_config(c['task']['model']); ds=init_instance_by_config(c['task']['dataset'])
assert sha(Path(inspect.getfile(type(m))).read_bytes())=='d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c'
assert c['task']['model']['kwargs']['seed']==20261123
class Done(Exception):pass
def first(loader):
    net=m.GRU_model.train(); assert net.rnn.dropout==0 and net.rnn.num_layers==2
    torch.cuda.set_device(m.device)
    flags=[torch.backends.cudnn.enabled,torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32]
    assert all(flags) and 'A100' in torch.cuda.get_device_name()
    print('RESULT environment',torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,torch.backends.cudnn.version(),flags)
    assert sha(b''.join(k.encode()+b'\0'+v.detach().cpu().numpy().tobytes() for k,v in net.state_dict().items()))=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
    data,w=next(iter(loader)); x=data[:,:,:-1].to(m.device).float(); y=data[:,-1,-1].to(m.device); w=w.to(m.device)
    assert x.shape==(800,20,20) and not x.requires_grad and finger(x)=='598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
    print('RESULT batch',finger(x),finger(y),finger(w))
    summaries={}
    for arm in ('N','E'):
        n=copy.deepcopy(net); saved={}
        if arm=='N': n.rnn.flatten_parameters()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
            if arm=='N':
                with record_function('N_GRU'): u,_=n.rnn(x)
                assert 'CudnnRnnBackward' in str(u.grad_fn) or any('CudnnRnnBackward' in str(f) for f,_ in u.grad_fn.next_functions)
            else:
                u=x
                for j in range(2):
                    wi,wh,bi,bh=[getattr(n.rnn,k+'_l'+str(j)) for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
                    with record_function(f'E_L{j}_input'): gates=linear(u,wi,bi)
                    if j==0:
                        saved.update(X=x.detach().clone(),W=wi.detach().clone(),bias=bi.detach().clone(),Y=gates.detach().clone())
                        gates.register_hook(lambda g:saved.update(G=g.detach().clone()))
                    h=u.new_zeros(len(u),64); states=[]
                    for g in gates.unbind(1):
                        a,b,c0=g.chunk(3,1); d,e,f=linear(h,wh,bh).chunk(3,1)
                        z=(b+e).sigmoid(); h=(1-z)*(c0+(a+d).sigmoid()*f).tanh()+z*h; states.append(h)
                    u=torch.stack(states,1)
            loss=m.loss_fn(n.fc_out(u[:,-1]).flatten(),y,w)
            loss.backward(); torch.cuda.synchronize()
        weights=(n.rnn.weight_ih_l0,n.rnn.bias_ih_l0)
        raw=[p.grad.detach().clone() for p in weights]
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in n.parameters())
        torch.nn.utils.clip_grad_value_(n.parameters(),3)
        clipped=[p.grad.detach().clone() for p in weights]; summaries[arm]=(raw,clipped)
        prof.export_chrome_trace(str(out/f'{arm}.json'))
        if arm=='E':
            saved.update(dW=raw[0],db=raw[1],clipped_dW=clipped[0],clipped_db=clipped[1])
            torch.save(saved,out/'E_operands.pt')
            print('RESULT E_operands',json.dumps({k:[list(v.shape),list(v.stride()),str(v.dtype),finger(v)] for k,v in saved.items()}))
            X=saved['X'].reshape(-1,20).double(); G=saved['G'].reshape(-1,192).double()
            for label,actual,ref in [('forward',saved['Y'].reshape(-1,192),linear(X,saved['W'].double(),saved['bias'].double())),('dW',raw[0],G.T@X),('db',raw[1],G.sum(0))]:
                delta=actual.double()-ref
                print('RESULT same_operand_FP64',label,float(delta.square().mean().sqrt()),float(delta.abs().max()))
        events=prof.events()
        scopes=[e for e in events if e.name==('N_GRU' if arm=='N' else 'E_L0_input') and str(e.device_type).endswith('CPU')]
        if len(scopes)!=1:
            print("RESULT scope_count",arm,len(scopes),"inspect exported trace")
        def tree(e):
            yield e
            for child in e.cpu_children: yield from tree(child)
        fw=[event for scope in scopes for event in tree(scope)]
        seq={e.sequence_nr for e in fw if e.sequence_nr>=0}
        bw=[e for e in events if e.name.startswith('autograd::engine::evaluate_function:') and e.sequence_nr in seq]
        def dispatch(roots):
            return sorted({(e.name,tuple(str(s) for s in e.input_shapes),k.name) for root in roots for e in tree(root) for k in e.kernels})
        print('RESULT dispatch',arm,json.dumps(dict(forward=dispatch(scopes),backward=dispatch(bw))))
        print('RESULT loss',arm,float(loss))
    for phase,ng,eg in zip(('raw','clipped'),summaries['N'],summaries['E']):
        print('RESULT N_E',phase,[[float((a.double()-b.double()).square().mean().sqrt()),float((a.double()-b.double()).abs().max())] for a,b in zip(ng,eg)])
    raise Done
m.train_epoch=first
try: m.fit(ds)
except Done: pass
else: raise RuntimeError('First batch hook did not run')
PY
grep '^RESULT ' "$out/run.log"
)
