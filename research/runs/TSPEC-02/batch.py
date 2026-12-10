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
native = npu_rnn.gru_layer_forward
calls = []
def fused(x,wi,wh,bi,bh):
    calls.append(tuple(x.shape))
    h = x.new_zeros(x.shape[0],wh.shape[1])
    seq = []
    for gates in F.linear(x,wi).unbind(1):
        h,_ = torch.ops.aten._thnn_fused_gru_cell(gates,F.linear(h,wh),h,bi,bh)
        seq.append(h)
    return torch.stack(seq,dim=1)
def run(layer):
    net = copy.deepcopy(model.ALSTM_model)
    assert type(model.train_optimizer) is torch.optim.Adam and not model.train_optimizer.state
    opt = torch.optim.Adam(net.parameters(),**model.train_optimizer.defaults)
    npu_rnn.gru_layer_forward = layer
    net.train()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    start = time.monotonic()
    pred = net(x)
    loss = model.loss_fn(pred,y)
    opt.zero_grad()
    loss.backward()
    grads = {k:p.grad.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
    torch.nn.utils.clip_grad_value_(net.parameters(),3.)
    opt.step()
    torch.npu.synchronize()
    elapsed = time.monotonic()-start
    net.eval()
    with torch.no_grad(): panel_pred = net(vx)
    print('BATCH',layer.__name__,elapsed,torch.npu.max_memory_allocated(),float(loss.detach()),float(model.loss_fn(panel_pred,vy)),flush=True)
    return {k:t.detach().cpu() for k,t in dict(grads,pred=pred,panel=panel_pred,**{'updated.'+k:p for k,p in net.named_parameters()}).items()}
a,b = run(native),run(fused)
assert len(calls)==4 and a.keys()==b.keys()
for k in a:
    torch.testing.assert_close(a[k],b[k],rtol=2e-3,atol=2e-5 if not k.startswith('updated.') else 1e-4)
print('PASS',json.dumps({k:float((a[k]-b[k]).abs().max()) for k in a}),calls)
