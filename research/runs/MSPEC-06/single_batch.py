import copy, hashlib, json, time
from pathlib import Path
import numpy as np
import torch, torch_npu, qlib
from torch.nn import functional as F
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model import npu_rnn, pytorch_alstm_ts as mod

assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() == '24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
cfg = YAML(typ='safe',pure=True).load(Path('/workspace/alstm_B_five_20261125/seeded.yaml').read_text())
qlib.init(**cfg['qlib_init'])
model = init_instance_by_config(cfg['task']['model'])
dataset = init_instance_by_config(cfg['task']['dataset'])
def panel(segment):
    view = dataset.prepare(segment,col_set=['feature','label'],data_key='learn')
    view.config(fillna_type='ffill+bfill')
    ids = torch.randperm(len(view),generator=torch.Generator().manual_seed(20261123))[:800].numpy()
    data = torch.from_numpy(np.ascontiguousarray(view[ids],dtype=np.float32)).to(model.device)
    return data[:,:,:-1],data[:,-1,-1]
x,y = panel('train')
vx,vy = panel('valid')

from collections import Counter
from contextlib import nullcontext
from first_layer import input_projection_only
from torch_npu.profiler import profile, ProfilerActivity
from torch.profiler import record_function

def run(candidate):
    net=copy.deepcopy(model.ALSTM_model)
    opt=torch.optim.Adam(net.parameters(),**model.train_optimizer.defaults)
    flags=torch.npu.matmul
    original=npu_rnn.F.linear
    layers={id(getattr(net.rnn,f'weight_{kind}_l{i}')):f'L{i}.{kind}'
            for kind in ('ih','hh') for i in range(2)}
    counts=Counter()
    def linear(x,w,b=None):
        label=layers.get(id(w),'other')
        expected=candidate and label=='L0.ih'
        assert bool(flags.allow_hf32)==expected
        counts[label,expected]+=1
        with record_function(f'projection.{label}'):
            return original(x,w,b)
    seq=[]
    net.att_net.register_forward_pre_hook(lambda m,args:seq.append(args[0].detach().clone()))
    # Keep the native body for FunctionType and capture L0/L1 with a separate profiler scope.
    scope=lambda:input_projection_only(npu_rnn,net.rnn,flags) if candidate else nullcontext()
    npu_rnn.F.linear=linear
    try:
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU]) as prof:
            with scope():
                active=npu_rnn.gru_layer_forward
                def observe(*args):
                    z=active(*args)
                    assert z.shape==(800,20,64) and z.device.type=='npu'
                    seq.append(z.detach().clone())
                    return z
                npu_rnn.gru_layer_forward=observe
                try:
                    torch.npu.synchronize()
                    torch.npu.reset_peak_memory_stats()
                    t=time.monotonic()
                    loss=model.loss_fn(net(x),y)
                    assert not flags.allow_hf32
                    loss.backward()
                    assert not flags.allow_hf32
                    torch.nn.utils.clip_grad_value_(net.parameters(),3.0)
                    grads=[p.grad.detach().clone() for p in net.parameters()]
                    opt.step()
                    torch.npu.synchronize()
                    seconds=time.monotonic()-t
                    peak=torch.npu.max_memory_allocated()
                    net.eval()
                    with torch.no_grad(): pred=net(vx)
                finally: npu_rnn.gru_layer_forward=active
        prof.export_chrome_trace(f'trace_{candidate}.json')
        assert len(seq)==6 and torch.equal(seq[1],seq[2]) and torch.equal(seq[4],seq[5])
        assert len(grads)==15 and not flags.allow_hf32
        state=[opt.state[p][k] for p in net.parameters() for k in ('exp_avg','exp_avg_sq')]
        vals=[loss,pred,*seq,*grads,*state,*net.parameters()]
        assert all(torch.isfinite(v).all() for v in vals)
        print('BATCH',candidate,'profiled_seconds',seconds,'peak',peak,'loss',float(loss.detach()),'validation_gap',float(pred[0]-pred[1]),'routes',dict(counts),flush=True)
        return [t.detach().cpu() for t in vals]
    finally: npu_rnn.F.linear=original

a,b=run(False),run(True)
print('DELTA', [float((x-y).abs().max()) for x,y in zip(a,b)],flush=True)
original=npu_rnn.gru_layer_forward
try:
    with input_projection_only(npu_rnn,model.ALSTM_model.rnn,torch.npu.matmul):
        raise RuntimeError('restoration witness')
except RuntimeError as e:
    assert str(e)=='restoration witness'
assert original is npu_rnn.gru_layer_forward and not torch.npu.matmul.allow_hf32
print('PASS',flush=True)
