"""Eight diagnostic updates. Same initial state and stream; each arm computes its own gradients."""
import copy,json,time,sys,statistics,random
from pathlib import Path
import torch,numpy as np,qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config as make
device=sys.argv[1]
if device=='npu':import torch_npu
torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
seed=20261123
cfg=YAML(typ='safe',pure=True).load(Path('/workspace/alstm_B_five_20261125/seeded.yaml').read_text());qlib.init(**cfg['qlib_init'])
ds=make(cfg['task']['dataset'])
def segment(k):
    v=ds.prepare(k,col_set=['feature','label'],data_key='learn');v.config(fillna_type='ffill+bfill');return v
tr,va=segment('train'),segment('valid');ids=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed))[:6400].reshape(8,800).numpy()
def batch(v,ii):
    raw=v[ii];return torch.tensor(raw[:,:,:-1].copy()).float(),torch.tensor(raw[:,-1,-1].copy())
batches=[batch(tr,i) for i in ids];valid=batch(va,np.linspace(0,len(va)-1,800,dtype=int))
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);cfg['task']['model']['kwargs'].update(seed=seed,GPU=-1)
wrapper=make(cfg['task']['model']);start=wrapper.ALSTM_model.cpu();arms=['oracle','native','scratch','comp'];models={};opts={};pars={};timings={k:[] for k in arms}
for k in arms:
    model=copy.deepcopy(start).double() if k=='oracle' else copy.deepcopy(start).to(device)
    models[k]=model; ps=list(model.parameters());pars[k]=ps if k in ('native','oracle') else [torch.zeros_like(p) for p in ps]
    opts[k]=torch.optim.Adam(pars[k],lr=.001)
err=[torch.zeros_like(p) for p in pars['comp']]
def sync():
    if device=='npu':torch.npu.synchronize()
def rms(xs,ys):
    return float(torch.cat([(x.detach().cpu().double()-y.detach().cpu().double()).flatten() for x,y in zip(xs,ys)]).square().mean().sqrt())
for step,(x,y) in enumerate(batches):
    for k in ['oracle']+arms[1+step%3:]+arms[1:1+step%3]:
        model=models[k];ps=list(model.parameters()); xx=x.to(ps[0]);yy=y.to(xx.device);w=torch.ones_like(yy,dtype=torch.float64)
        sync();t=time.perf_counter();model.zero_grad();pred=model(xx);wrapper.loss_fn(pred,yy,w).backward();torch.nn.utils.clip_grad_value_(ps,3.)
        with torch.no_grad():
            if k in ('scratch','comp'):
                for p,q in zip(ps,pars[k]):q.grad=p.grad
            opts[k].step()
            if k=='scratch':torch._foreach_add_(ps,pars[k])
            if k=='comp':
                add=torch._foreach_sub(pars[k],err);new=torch._foreach_add(ps,add);err=torch._foreach_sub(torch._foreach_sub(new,ps),add);torch._foreach_copy_(ps,new)
            if k in ('scratch','comp'):torch._foreach_zero_(pars[k])
        sync();timings[k].append(time.perf_counter()-t)
    if step in (0,3,7):
        result={}
        for k in arms:
            mod=models[k];p=next(mod.parameters())
            with torch.no_grad():
                z=valid[0].to(p); h=mod.net(z);from qlib.contrib.model.npu_rnn import rnn_forward
                seq=rnn_forward(mod.rnn,h);att=(seq*mod.att_net(seq)).sum(1);pred=mod(z);score=-float(wrapper.loss_fn(pred,valid[1].to(p.device),torch.ones_like(valid[1],device=p.device,dtype=torch.float64)))
            if k=='oracle':ref=(seq,att,pred,score);continue
            states=lambda name,field:[opts[name].state[t][field] for t in pars[name]]
            result[k]=dict(weights=rms(mod.parameters(),models['oracle'].parameters()),gradient=rms([t.grad for t in mod.parameters()],[t.grad for t in models['oracle'].parameters()]),m=rms(states(k,'exp_avg'),states('oracle','exp_avg')),v=rms(states(k,'exp_avg_sq'),states('oracle','exp_avg_sq')),sequence=rms([seq],[ref[0]]),attention=rms([att],[ref[1]]),prediction=rms([pred],[ref[2]]),valid_score=score,score_delta=score-ref[3])
        print('WINDOW',json.dumps(dict(step=step+1,device=device,results=result)),flush=True)
print('TIMING',json.dumps({k:statistics.median(v[1:]) for k,v in timings.items()}))
