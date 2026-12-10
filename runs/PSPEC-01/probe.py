from matrix import product
from pathlib import Path
import json, time, hashlib, statistics
import torch, torch_npu
import torch.nn.functional as F
import numpy as np

def emit(k,x):
    print(k,json.dumps(x,allow_nan=False),flush=True)

def resident(x):return x.detach().cpu().tolist()
def digest(x):return hashlib.sha256(x).hexdigest()
torch.set_num_threads(1)
assert not torch.npu.matmul.allow_hf32
# The three neighboring cohorts distinguish even ties from truncation / ties away.
vals=torch.tensor([1+q/2048 for q in [1,3,5]]+[-1-q/2048 for q in [1,3,5]])
for k in [20,64]:
    a=torch.zeros(256,k); b=torch.zeros(k,192)
    a[:,0]=vals.repeat(43)[:256]; b[0]=1
    for side in ['left','right']:
        if side=='right':
            a[:,0]=1;b[0]=vals.repeat(32)
        A,B=a.npu(),b.npu()
        c=product(A,B).cpu()
        torch.npu.matmul.allow_hf32=True
        try:y=F.linear(A,B.T,torch.zeros(192,device='npu')).cpu()
        finally:torch.npu.matmul.allow_hf32=False
        sl=(slice(0,6),0) if side=='left' else (0,slice(0,6))
        expected=[1,1+2/1024,1+2/1024,-1,-1-2/1024,-1-2/1024]
        emit('ties',dict(K=k,side=side,c=resident(c[sl]),b=resident(y[sl]),expected=expected))
        assert resident(c[sl])==expected,'explicit RNE tie witness failed'
import qlib
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
import qlib.contrib.model.npu_rnn as rnn
cfg=YAML(typ='safe').load(Path('/workspace/gru_alignment/GRU-N01_qf3bn2t1/npu.yaml'))
qlib.init(**cfg['qlib_init'])
net=init_instance_by_config(cfg['task']['model']).GRU_model.eval()
weight_sha=digest(b''.join(k.encode()+bytes(1)+t.cpu().numpy().tobytes() for k,t in net.state_dict().items()))
assert weight_sha=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
v=init_instance_by_config(cfg['task']['dataset']).prepare('valid',col_set=['feature','label'],data_key='infer');v.config(fillna_type='ffill+bfill')
idx=v.get_index();dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
ids=np.array([i for j in np.linspace(0,len(days)-1,8,dtype=int) for i in sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32]])
x=torch.from_numpy(np.ascontiguousarray(v[ids][:,:,:-1]));xs=digest(x.numpy().tobytes());ix=digest(str(idx[ids].tolist()).encode())
assert xs=='713724cb84eb1328034c2314f73007e2dd5ccbf60428b1f7cebb4f0f5be6da3f' and ix=='c9fc948bf28f5fb25d956d04be82b6e9d193f9f1129017a9ba0a6c8ac42d8b74'
import copy
cpu=copy.deepcopy(net).cpu().double()
with torch.no_grad():ref=cpu(x.double()).flatten()
x=x.npu()
def layer(x,wi,wh,bi,bh):
    batch,seq,k=x.shape;H=wh.shape[1]
    g=(product(x.reshape(-1,k),wi.T)+bi).reshape(batch,seq,3*H)
    h=x.new_zeros(batch,H); states=[]
    for gt in g.unbind(1):
        ir,iz,inn=gt.chunk(3,1);hr,hz,hn=(product(h,wh.T)+bh).chunk(3,1)
        r=(ir+hr).sigmoid();z=(iz+hz).sigmoid()
        n=(inn+r*hn).tanh();h=(1-z)*n+z*h
        states.append(h)
    return torch.stack(states,1)
orig=rnn.gru_layer_forward
def evaluate(mode,x):
    torch.npu.matmul.allow_hf32=mode=='B'
    try:h=rnn.rnn_forward(net.rnn,x)
    finally:torch.npu.matmul.allow_hf32=False
    return net.fc_out(h[:,-1]).flatten()
with torch.no_grad():
    for mode in ['A','B','C']:
        rnn.gru_layer_forward=layer if mode=='C' else orig
        evaluate(mode,x);torch.npu.synchronize();times=[]
        for _ in range(3):
            t=time.monotonic();y=evaluate(mode,x);torch.npu.synchronize();times.append(time.monotonic()-t)
        y=y.cpu()
        emit('panel',dict(mode=mode,seconds=statistics.median(times),score=y.tolist(),fp64_rms=(y.double()-ref).square().mean().sqrt().item()))
emit('identity',dict(weight=weight_sha,x=xs,index=ix))
