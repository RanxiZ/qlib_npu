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


def audit(loader):
    data,w=next(iter(loader))
    x=data[:,:,:-1].float().contiguous()
    assert hashlib.sha256(x.numpy().tobytes()).hexdigest()=='598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
    assert hashlib.sha256(Path(cells.__file__).read_bytes()).hexdigest()=='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    net=m.GRU_model
    loss=m.loss_fn(net(x.npu()),data[:,-1,-1].npu(),w.npu())
    nodes=set()
    todo=[loss.grad_fn]
    while todo:
        n=todo.pop()
        if n in nodes: continue
        nodes.add(n)
        todo.extend(c for c,_ in n.next_functions if c is not None)
    for layer in range(2):
        param=getattr(net.rnn,'weight_hh_l'+str(layer))
        leaf,=[n for n in nodes if getattr(n,'variable',None) is param]
        ts=[n for n in nodes if any(c is leaf for c,_ in n.next_functions)]
        projs=[n for n in nodes if any(c in ts for c,_ in n.next_functions)]
        print('GRAPH',layer,[n.name() for n in ts],[(n.name(),tuple(n._saved_mat1.shape)) for n in projs],flush=True)
        assert len(ts)==len(projs)==20 and all('AddmmBackward' in n.name() and tuple(n._saved_mat1.shape)==(800,64) for n in projs)
    loss.backward()
    print('PASS',flush=True)
    raise StopIteration
m.train_epoch=audit
try:m.fit(ds)
except StopIteration:pass
