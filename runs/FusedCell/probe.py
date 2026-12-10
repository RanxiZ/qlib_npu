"""One isolated NPU graph, no recorder or full training."""
import copy, hashlib, json, statistics, time
from pathlib import Path

import numpy as np
import qlib
import torch
import torch_npu
from torch.nn import functional as F
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
import qlib.contrib.model.npu_rnn as cells

root = Path('/workspace/gru_alignment')
cfg = YAML(typ='safe').load(root/'GRU-N01_qf3bn2t1/npu.yaml')
qlib.init(**cfg['qlib_init'])
torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
assert not torch.npu.matmul.allow_hf32
m = init_instance_by_config(cfg['task']['model'])
ds = init_instance_by_config(cfg['task']['dataset'])
valid = ds.prepare('valid', col_set=['feature','label'], data_key='infer')
valid.config(fillna_type='ffill+bfill')
index = valid.get_index()
dates = index.get_level_values('datetime')
days = dates.unique().sort_values()
ids = [i for j in np.linspace(0,len(days)-1,8,dtype=int)
       for i in sorted(np.flatnonzero(dates == days[j]),key=lambda n:index[n][1])[:32]]
panel = torch.from_numpy(np.ascontiguousarray(valid[np.array(ids)][:,:,:-1]))
assert hashlib.sha256(panel.numpy().tobytes()).hexdigest() == '713724cb84eb1328034c2314f73007e2dd5ccbf60428b1f7cebb4f0f5be6da3f'
native = cells.gru_layer_forward

def fused(x,wi,wh,bi,bh):
    assert x.device.type == "npu" and not torch.npu.matmul.allow_hf32
    h = x.new_zeros(x.shape[0],wh.shape[1])
    seq = []
    for gates in F.linear(x,wi).unbind(1):
        h,_ = torch.ops.aten._thnn_fused_gru_cell(gates,F.linear(h,wh),h,bi,bh)
        seq.append(h)
    return torch.stack(seq,dim=1)

def cpu_tensor(x):
    return x.detach().cpu().double()

def pack(seq):
    return torch.cat([cpu_tensor(t).reshape(-1) for t in seq])

def rms(x):
    return x.square().mean().sqrt().item()

def emit(key, **values):
    print(key,json.dumps(values,allow_nan=False),flush=True)

def run(loader):
    data,weight = next(iter(loader))
    x = data[:,:,:-1].float().contiguous()
    y = data[:,-1,-1]
    assert tuple(x.shape)==(800,20,20)
    assert hashlib.sha256(x.numpy().tobytes()).hexdigest()=='598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
    for step in (0,2456):
        snapshot = torch.load(root/f'p2_order_retry_N5hi2R/before_{step}.pt',map_location='cpu',weights_only=True)
        for mode in ('REF','N01','fused'):
            dev = 'cpu' if mode=='REF' else 'npu'
            dtype = torch.float64 if dev=='cpu' else torch.float32
            cells.gru_layer_forward = fused if mode=='fused' else native
            net = copy.deepcopy(m.GRU_model).to(dev,dtype)
            net.load_state_dict({k:v[0] for k,v in snapshot.items()})
            opt = torch.optim.Adam(net.parameters(),lr=m.lr)
            for k,p in net.named_parameters():
                opt.state[p]={key:(t.clone() if key=='step' else t.to(dev,dtype).clone())
                              for key,t in snapshot[k][2].items()}
            xx=x.to(dev,dtype).detach().requires_grad_()
            yy=y.to(dev) if dev=='npu' else y.double()
            ww=weight.to(dev) if dev=='npu' else weight.double()
            with torch.no_grad():
                pre=cpu_tensor(net(panel.to(dev,dtype)))
            if mode=='REF' and step==0:
                pairs=[]
                for start in range(0,len(pre),32):
                    order=pre[start:start+32].argsort()+start
                    gaps=pre[order].diff()
                    pos=(gaps>0).nonzero().flatten()
                    pos=pos[gaps[pos].argsort()]
                    pairs.extend([(int(order[j]),int(order[j+1])) for j in (pos[0],pos[len(pos)//2])])
                left,right=zip(*pairs)
            m.loss_fn(net(xx),yy,ww).backward()
            assert all(p.grad.device==xx.device for p in net.parameters())
            grads={k:cpu_tensor(p.grad) for k,p in net.named_parameters()}
            torch.nn.utils.clip_grad_value_(net.parameters(),3)
            opt.step()
            with torch.no_grad():
                post=cpu_tensor(net(panel.to(dev,dtype)))
            vals=dict(pre=pre,post=post,dx=cpu_tensor(xx.grad),theta=pack(net.parameters()),grad=pack(grads.values()))
            if mode=='REF':
                reference=vals
                ref_grads=grads
            else:
                if mode == 'N01':
                    baseline = vals
                else:
                    for key in vals:
                        torch.testing.assert_close(vals[key], baseline[key], rtol=2e-3, atol=1e-4 if key=='theta' else 2e-5)
                err={k:v-reference[k] for k,v in vals.items()}
                details={k:rms(v) for k,v in err.items()}
                for k in ('pre','post'):
                    gap=err[k][list(left)]-err[k][list(right)]
                    details[k+'_near']=rms(gap[::2])
                    details[k+'_ordinary']=rms(gap[1::2])
                emit('numeric',step=step,arm=mode,rms=details,grad_by_name={k:rms(v-ref_grads[k]) for k,v in grads.items()})
    infer_size=min(m.pred_batch_size,261207)
    tail=261207 % m.pred_batch_size
    emit('shapes',train=800,infer=infer_size,tail=tail)
    def bench(call):
        for _ in range(3):call()
        torch.npu.synchronize()
        base=torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        times=[]
        for _ in range(5):
            t=time.perf_counter()
            for _ in range(3):call()
            torch.npu.synchronize()
            times.append((time.perf_counter()-t)/3)
        return dict(seconds=statistics.median(times),blocks=times,peak_bytes=torch.npu.max_memory_allocated(),extra_bytes=torch.npu.max_memory_allocated()-base)
    for mode,fn in [('N01',native),('fused',fused)]:
        cells.gru_layer_forward=fn
        net=copy.deepcopy(m.GRU_model)
        opt=torch.optim.Adam(net.parameters(),lr=m.lr)
        tx=x.npu()
        def train():
            opt.zero_grad()
            loss=m.loss_fn(net(tx),yy,ww)
            loss.backward()
            torch.nn.utils.clip_grad_value_(net.parameters(),3)
            opt.step()
        @torch.no_grad()
        def forward():
            return net(tx)
        results={'train_forward_backward_clip_adam':bench(train),'forward_train_shape':bench(forward)}
        phases=[[],[],[]]
        for _ in range(7):
            opt.zero_grad()
            torch.npu.synchronize()
            start=time.perf_counter()
            loss=m.loss_fn(net(tx),yy,ww)
            torch.npu.synchronize()
            mid=time.perf_counter()
            loss.backward()
            torch.npu.synchronize()
            end=time.perf_counter()
            torch.nn.utils.clip_grad_value_(net.parameters(),3)
            opt.step()
            torch.npu.synchronize()
            for acc,d in zip(phases,(mid-start,end-mid,time.perf_counter()-end)):
                acc.append(d)
        results['synchronized_phase_seconds']=dict(zip(('forward_and_loss','backward','clip_adam'),[statistics.median(v[2:]) for v in phases]))
        for n in sorted({infer_size,tail}-{0}):
            tx=x.repeat((n+799)//800,1,1)[:n].npu()
            results['infer_'+str(n)]=bench(forward)
        emit('performance',arm=mode,results=results)
        if mode=='fused':
            tx=x.npu()
            prof=torch_npu.profiler
            with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU]) as trace:
                train()
                torch.npu.synchronize()
            trace.export_chrome_trace('joint_trace.json')
            raw=json.loads(Path('joint_trace.json').read_text())
            events=raw if isinstance(raw,list) else raw['traceEvents']
            from collections import Counter
            pids={e.get('pid') for e in events if e.get('name')=='process_name'
                  and ('ascend' in str(e.get('args')).lower() or 'hardware' in str(e.get('args')).lower())}
            names=Counter(e.get('name','') for e in events if e.get('pid') in pids and e.get('ph')=='X')
            emit('trace',hardware_events=sum(names.values()),names=names.most_common(30))
    raise Completed

class Completed(Exception):pass
m.train_epoch=run
try:m.fit(ds)
except Completed: print('PASS',flush=True)
