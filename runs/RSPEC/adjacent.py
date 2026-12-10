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


import itertools
from unittest.mock import patch
def audit(loader):
    nets=[copy.deepcopy(m.GRU_model) for _ in range(2)]
    opts=[torch.optim.Adam(net.parameters(),**m.train_optimizer.defaults) for net in nets]
    linear=F.linear
    for step,(data,w) in enumerate(itertools.islice(loader,2)):
        x=data[:,:,:-1].float().contiguous(); print('BATCH',step,hashlib.sha256(x.numpy().tobytes()).hexdigest())
        if step==0: assert hashlib.sha256(x.numpy().tobytes()).hexdigest()=='598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
        rows=[]
        for arm,(net,opt) in enumerate(zip(nets,opts)):
            opt.zero_grad(); params=[net.rnn.weight_hh_l0,net.rnn.weight_hh_l1]
            tape={p:[] for p in params}
            def project(h,weight,bias=None):
                if weight not in tape: return linear(h,weight,bias)
                out=linear(h,weight.detach(),bias)
                out.retain_grad(); tape[weight].append((h.detach(),out))
                return out
            with patch.object(F,'linear',project if arm else linear):
                pred=net(x.npu())
            m.loss_fn(pred,data[:,-1,-1].npu(),w.npu()).backward()
            if arm:
                for p,records in tape.items():
                    assert p.grad is None and len(records)==20
                    p.grad=torch.cat([g.grad for h,g in records]).T @ torch.cat([h for h,g in records])
            raw=[p.grad.detach().clone() for p in params]
            torch.nn.utils.clip_grad_value_(net.parameters(),3)
            opt.step()
            with torch.no_grad(): panel_out=net(panel.npu())
            rows.append(dict(pred=pred.detach(),panel=panel_out,**{f'{name}_{j}':v.detach() for j,p in enumerate(params) for name,v in [('raw',raw[j]),('clip',p.grad),('m',opt.state[p]['exp_avg']),('v',opt.state[p]['exp_avg_sq']),('param',p)]}))
        if step==0: assert torch.equal(rows[0]['pred'],rows[1]['pred'])
        diffs={}
        for k,a in rows[0].items():
            b=rows[1][k]
            torch.testing.assert_close(a,b,rtol=.002,atol=.0001)
            diffs[k]=float((a.cpu().double()-b.cpu().double()).square().mean().sqrt())
        print('DELTA',step,json.dumps(diffs),flush=True)
    print('PASS',flush=True)
    raise StopIteration
m.train_epoch=audit
try:m.fit(ds)
except StopIteration:pass
