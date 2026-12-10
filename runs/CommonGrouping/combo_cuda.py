import base64,copy,json,time,hashlib,itertools,torch,qlib,numpy as np
from pathlib import Path
from torch.nn import functional as F
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
cfg=YAML(typ='safe').load(Path('/tmp/gru_c_five_ekfydv9_/seeded.yaml')); torch.set_num_threads(1); torch.backends.mkldnn.enabled=False
qlib.init(**cfg['qlib_init']); m=init_instance_by_config(cfg['task']['model']); ds=init_instance_by_config(cfg['task']['dataset'])
v=ds.prepare('valid',col_set=['feature','label'],data_key='infer');v.config(fillna_type='ffill+bfill');idx=v.get_index(); dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
ids=np.concatenate([sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32] for j in np.linspace(0,len(days)-1,8,dtype=int)])
panel=torch.from_numpy(np.ascontiguousarray(v[ids][:,:,:-1])); sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(panel.numpy().tobytes())=='713724cb84eb1328034c2314f73007e2dd5ccbf60428b1f7cebb4f0f5be6da3f'
assert sha(b''.join(k.encode()+bytes(1)+p.cpu().numpy().tobytes() for k,p in m.GRU_model.state_dict().items()))=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
def score(net,x,mode):
    if mode=='ref': return net.fc_out(net.rnn(x)[0][:,-1]).flatten()
    if mode.split('+')[0]=='native': return net(x).flatten()
    for l in range(2):
        wi,wh,bi,bh=[getattr(net.rnn,f'{k}_l{l}') for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
        gates=F.linear(x,wi,bi); h=x.new_zeros(len(x),64); seq=[]
        for t in range(x.shape[1]):
            i,j,k=gates[:,t].chunk(3,-1); a,b,c=F.linear(h,wh,bh).chunk(3,-1)
            r=(i+a).sigmoid(); z=(j+b).sigmoid(); h=(1-z)*(k+r*c).tanh()+z*h; seq.append(h)
        x=torch.stack(seq,1)
    return net.fc_out(x[:,-1]).flatten()
step=torch.optim.Adam.step
@torch.no_grad()
def compensated(opt):
    group,=opt.param_groups; ps=group["params"]; previous=torch._foreach_add(ps,0.0)
    torch._foreach_zero_(ps); step(opt)
    errors=[opt.state[p]["residual"] if "residual" in opt.state[p] else opt.state[p].setdefault("residual",torch.zeros_like(p)) for p in ps]
    inc=torch._foreach_sub(ps,errors); new=torch._foreach_add(previous,inc)
    torch._foreach_copy_(errors,torch._foreach_sub(torch._foreach_sub(new,previous),inc));torch._foreach_copy_(ps,new)

class Done(Exception):pass
def probe(loader):
    modes=['ref','native','group','native+wb','group+wb']; nets=[copy.deepcopy(m.GRU_model).cpu().double()]+[copy.deepcopy(m.GRU_model) for _ in modes[1:]]
    opts=[torch.optim.Adam(n.parameters(),lr=m.lr) for n in nets]; digest=hashlib.sha256()
    for step,(data,w) in enumerate(itertools.islice(loader,8),1):
        x=data[:,:,:-1].float().contiguous(); y=data[:,-1,-1]; assert step!=1 or sha(x.numpy().tobytes())=='598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
        for a in (x,y,w): digest.update(a.contiguous().numpy().tobytes())
        for mode,n,opt in zip(modes,nets,opts):
            p=next(n.parameters()); xx=x.to(p); yy=y.to(p.device); ww=w.to(p.device); before=[q.detach().clone() for q in n.parameters()]
            if mode!='ref': torch.cuda.synchronize()
            start=time.monotonic(); opt.zero_grad(); loss=m.loss_fn(score(n,xx,mode),yy.double() if mode=='ref' else yy,ww.double() if mode=='ref' else ww);loss.backward();torch.nn.utils.clip_grad_value_(n.parameters(),3); (compensated(opt) if mode.endswith("+wb") else opt.step())
            if mode!='ref': torch.cuda.synchronize()
            ms=(time.monotonic()-start)*1000; grad=torch.cat([q.grad.flatten() for q in n.parameters()]).cpu().double(); upd=torch.cat([(q.detach().double()-b.double()).flatten() for q,b in zip(n.parameters(),before)]).cpu()
            if mode=='ref': rg,ru=grad,upd
            if step>=3: print("time_ms",step,mode,ms,flush=True)
            if step==8:
                with torch.no_grad(): pred=score(n,panel.to(p),mode).cpu().numpy()
                with torch.no_grad(): common=score(copy.deepcopy(n).cpu().double(),panel.double(),'ref').numpy()
                print('cpu_readout',mode,base64.b85encode(common.tobytes()).decode(),flush=True)
                print('window',step,mode,ms,(grad-rg).square().mean().sqrt().item(),(upd-ru).square().mean().sqrt().item(),base64.b85encode(pred.tobytes()).decode(),flush=True)
    print('batches',step,digest.hexdigest()); assert step==8; raise Done
m.train_epoch=probe
try:m.fit(ds)
except Done:pass
