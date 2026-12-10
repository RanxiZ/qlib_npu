(
echo '===== A100_COPY_BEGIN: GRU_GROUP_WB8 ====='
u=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) && busy=$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader) && [ -n "$u" ] && [ -z "$busy" ] || { echo 'GPU 2 unavailable'; echo '===== A100_COPY_END: GRU_GROUP_WB8 ====='; exit 1; }
d=$(mktemp -d /tmp/gru_group_wb8_XXXXXX) && cd "$d" || exit 1
echo "output=$d"; CUDA_VISIBLE_DEVICES="$u" NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 timeout 600 python3 -u - >run.log 2>&1 <<'PY'
import base64,copy,hashlib,itertools,time,torch,qlib,numpy as np
from pathlib import Path
from torch.nn import functional as F
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
sha=lambda b:hashlib.sha256(b).hexdigest(); pack=lambda t:base64.b85encode(t.detach().cpu().numpy().tobytes()).decode()
step=torch.optim.Adam.step
@torch.no_grad()
def compensated(opt):
    group,=opt.param_groups; ps=group["params"]; previous=torch._foreach_add(ps,0.0)
    torch._foreach_zero_(ps); step(opt)
    errors=[opt.state[p]["residual"] if "residual" in opt.state[p] else opt.state[p].setdefault("residual",torch.zeros_like(p)) for p in ps]
    inc=torch._foreach_sub(ps,errors); new=torch._foreach_add(previous,inc)
    torch._foreach_copy_(errors,torch._foreach_sub(torch._foreach_sub(new,previous),inc));torch._foreach_copy_(ps,new)
torch.set_num_threads(1);torch.backends.mkldnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.backends.cudnn.enabled and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
c=YAML(typ='safe').load(Path('/tmp/gru_c_five_ekfydv9_/seeded.yaml'));qlib.init(**c['qlib_init']);m=init_instance_by_config(c['task']['model']);ds=init_instance_by_config(c['task']['dataset'])
assert sha(b''.join(k.encode()+bytes(1)+p.cpu().numpy().tobytes() for k,p in m.GRU_model.state_dict().items()))=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
v=ds.prepare('valid',col_set=['feature','label'],data_key='infer');v.config(fillna_type='ffill+bfill');idx=v.get_index();dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
ids=np.concatenate([sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32] for j in np.linspace(0,len(days)-1,8,dtype=int)])
panel=torch.from_numpy(np.ascontiguousarray(v[ids][:,:,:-1]));assert sha(panel.numpy().tobytes())=='713724cb84eb1328034c2314f73007e2dd5ccbf60428b1f7cebb4f0f5be6da3f'
def score(n,x,group):
    if not group:return n.fc_out(n.rnn(x)[0][:,-1]).flatten()
    for l in range(2):
        wi,wh,bi,bh=[getattr(n.rnn,f'{k}_l{l}') for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
        gates=F.linear(x,wi,bi); h=x.new_zeros(len(x),64); seq=[]
        for t in range(x.shape[1]):
            i,j,k=gates[:,t].chunk(3,-1);a,b,c=F.linear(h,wh,bh).chunk(3,-1)
            r=(i+a).sigmoid();z=(j+b).sigmoid();h=(1-z)*(k+r*c).tanh()+z*h;seq.append(h)
        x=torch.stack(seq,1)
    return n.fc_out(x[:,-1]).flatten()
class Done(Exception):pass
def probe(loader):
    arms=[(g,w,copy.deepcopy(m.GRU_model)) for g,w in itertools.product((0,1),repeat=2)]
    opts=[torch.optim.Adam(n.parameters(),lr=m.lr) for g,w,n in arms]; times=[[] for _ in arms];digest=hashlib.sha256()
    for j,(data,w) in enumerate(itertools.islice(loader,8),1):
        x=data[:,:,:-1].float().contiguous();y=data[:,-1,-1]
        for a in (x,y,w):digest.update(a.contiguous().numpy().tobytes())
        x,y,w=x.cuda(),y.cuda(),w.cuda()
        for (g,wb,n),opt,ts in zip(arms,opts,times):
            torch.cuda.synchronize();t=time.monotonic();opt.zero_grad();m.loss_fn(score(n,x,g),y,w).backward();torch.nn.utils.clip_grad_value_(n.parameters(),3);compensated(opt) if wb else opt.step()
            torch.cuda.synchronize();ts.append((time.monotonic()-t)*1000)
    assert j==8 and digest.hexdigest()=='14200e68a042be0d57f9a05b55df5fce25145bd93fb00c36967c6c857b2139d8'
    with torch.no_grad():
        for (g,wb,n),ts in zip(arms,times): print('arm',g,wb,ts[2:],pack(score(n,panel.cuda(),g)),pack(score(copy.deepcopy(n).cpu().double(),panel.double(),False)),flush=True)
    print('batches',j,digest.hexdigest());raise Done
m.train_epoch=probe
try:m.fit(ds)
except Done:pass
PY
rc=$?; if [ "$rc" -eq 0 ]; then grep -E '^(arm|batches)' run.log; else tail -8 run.log; fi; echo "exit=$rc"; echo '===== A100_COPY_END: GRU_GROUP_WB8 ====='; exit "$rc"
)
