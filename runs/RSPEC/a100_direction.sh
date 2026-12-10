(
set -euo pipefail
echo GRU_RSPEC02_BEGIN
trap 'echo "GRU_RSPEC02_END status=$?"' EXIT
cd /home/h60072769/qlib/examples
gpu=$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)
[[ "$gpu" == GPU-* ]] || exit 1
export CUDA_VISIBLE_DEVICES="$gpu"
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name --format=csv,noheader
log=$(mktemp /tmp/gru_rspec02.XXXXXX)
echo "local_log=$log"
PYTHONHASHSEED=20261123 python3 -u - >"$log" 2>&1 <<'PY' || { tail -12 "$log"; exit 1; }
import copy, hashlib, inspect as inspectlib, itertools, torch, qlib, json
from pathlib import Path
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from torch.nn import functional as F
cfg=Path('/tmp/gru_a100_five_135o7yej/seeded.yaml'); assert hashlib.sha256(cfg.read_bytes()).hexdigest()=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
c=YAML(typ='safe').load(cfg)
assert c['task']['model']['kwargs']['seed']==20261123 and torch.backends.cudnn.enabled and torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32
qlib.init(**c['qlib_init']); m=init_instance_by_config(c['task']['model']); ds=init_instance_by_config(c['task']['dataset'])
assert hashlib.sha256(Path(inspectlib.getfile(type(m))).read_bytes()).hexdigest()=='d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c'
valid=ds.prepare('valid',col_set=['feature','label'],data_key='infer'); valid.config(fillna_type='ffill+bfill')
import numpy as np
idx=valid.get_index(); dates=idx.get_level_values('datetime'); days=dates.unique().sort_values()
ids=[i for j in np.linspace(0,len(days)-1,8,dtype=int) for i in sorted(np.flatnonzero(dates==days[j]),key=lambda n:idx[n][1])[:32]]
panel=torch.from_numpy(np.ascontiguousarray(valid[np.array(ids)][:,:,:-1])); assert hashlib.sha256(panel.numpy().tobytes()).hexdigest()=='713724cb84eb1328034c2314f73007e2dd5ccbf60428b1f7cebb4f0f5be6da3f'
def stats(delta):
    assert torch.isfinite(delta).all()
    return [float(delta.square().mean().sqrt()),float(delta.abs().max())]
def inspect(loader):
    nets=[copy.deepcopy(m.GRU_model) for _ in range(3)]
    digest=hashlib.sha256()
    for k,v in nets[0].state_dict().items(): digest.update(k.encode()+bytes(1)+v.detach().cpu().numpy().tobytes())
    assert digest.hexdigest()=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
    torch.cuda.set_device(m.device)
    print('GPU/cuDNN/matmul TF32',torch.cuda.get_device_name(),torch.backends.cudnn.version(),torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32)
    assert 'A100' in torch.cuda.get_device_name() and not nets[0].rnn.dropout
    assert type(m.train_optimizer) is torch.optim.Adam and not m.train_optimizer.state
    opts=[torch.optim.Adam(n.parameters(),**m.train_optimizer.defaults) for n in nets]
    for step,(data,w) in enumerate(itertools.islice(loader,2)):
        x=data[:,:,:-1].float().cuda(); y=data[:,-1,-1].cuda(); rows=[]
        assert hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()==('598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5','d1e00e1d7ac400d361d65de4f9d743f3017360191274e466b5a1b35f1c9796ba')[step]
        for arm,(n,opt) in enumerate(zip(nets,opts)):
            opt.zero_grad(); u=x; tapes=[]
            if arm:
                for j in range(2):
                    wi,wh,bi,bh=[getattr(n.rnn,k+'_l'+str(j)) for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
                    h=u.new_zeros(len(u),64); hs=[]; records=[]
                    for g in F.linear(u,wi,bi).unbind(1):
                        hg=F.linear(h,wh,bh); hg.retain_grad(); records.append((hg,h.detach()))
                        a,b,c0=g.chunk(3,1); d,e,f=hg.chunk(3,1); r=(a+d).sigmoid(); z=(b+e).sigmoid()
                        h=(1-z)*(c0+r*f).tanh()+z*h; hs.append(h)
                    u=torch.stack(hs,1); tapes.append((wh,records))
                pred=n.fc_out(u[:,-1]).flatten()
            else:
                seq,_=n.rnn(x); assert 'CudnnRnnBackward' in str(seq.grad_fn) or any('CudnnRnnBackward' in str(fn) for fn,_ in seq.grad_fn.next_functions)
                pred=n.fc_out(seq[:,-1]).flatten()
            m.loss_fn(pred,y,w.cuda()).backward()
            before={k:p.grad.detach().clone() for k,p in n.named_parameters()}
            if step==0 and arm==1: bp,bg=pred.detach(),before
            if step==0 and arm==2: assert torch.equal(pred,bp) and all(torch.equal(before[k],bg[k]) for k in bg)
            if arm==2:
                for wh,t in tapes: wh.grad=torch.cat([g.grad for g,h in t]).T @ torch.cat([h for g,h in t])
            raw={k:p.grad.detach().clone() for k,p in n.named_parameters()}
            torch.nn.utils.clip_grad_value_(n.parameters(),3); opt.step()
            rows.append({k:[raw[k],p.grad,opt.state[p]['exp_avg'],opt.state[p]['exp_avg_sq'],p.detach()] for k,p in n.named_parameters()})
        with torch.no_grad(): scores=[n(panel.to(m.device).float()).double().reshape(8,32) for n in nets]
        for arm in (1,2):
            delta=scores[arm]-scores[0]; i,j=torch.triu_indices(32,32,1)
            print('panel',step,'ABC'[arm],stats(delta), 'within_day_pair_gap',stats(delta[:,i]-delta[:,j]))
        for k in rows[0]:
            print('param',step,k,json.dumps([[stats(a.double()-b.double()) for a,b in zip(row[k],rows[0][k])] for row in rows[1:]]))
    assert step==1
    raise StopIteration
m.train_epoch=inspect
try:m.fit(ds)
except StopIteration:pass
PY
grep -E '^(GPU|panel |param )' "$log"
)
