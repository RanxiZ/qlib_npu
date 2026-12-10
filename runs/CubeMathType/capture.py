"""Capture the original first-batch L0 projection, with no optimizer update."""
import hashlib
from pathlib import Path
import sys
import torch
import torch_npu
from torch.nn import functional as F
from qlib.cli.run import run
from qlib.contrib.model.GRU_NPU import GRU_NPU

def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

class Captured(Exception):
    pass

def first(model, loader):
    data, weight = next(iter(loader))
    x = data[:, :, :-1].float().contiguous()
    assert digest(x) == '598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
    net = model.GRU_model
    w, b = net.rnn.weight_ih_l0, net.rnn.bias_ih_l0
    assert digest(w) == '4a46980775a51a9a1cfaf0a0551fef4d6bd840dd12b11e5ac9fcd52e340c18b2'
    assert digest(b) == 'bc1b80e4af08a94ad26f34653908dc54e657fbebddbf10c13b1b67e35ca50112'
    old = F.linear
    captured = []
    def tap(x, weight, bias=None):
        y = old(x, weight, bias)
        if weight is w:
            captured.append(y)
        return y
    F.linear = tap
    try:
        pred = net(x.npu())
        y, = captured
        g, = torch.autograd.grad(model.loss_fn(pred, data[:, -1, -1].npu(), weight.npu()), y)
    finally:
        F.linear = old
    values = dict(X=x, W=w, b=b, G=g)
    torch.save({k: t.detach().cpu() for k, t in values.items()}, 'operands.pt')
    print('OPERANDS', {k: digest(t) for k, t in values.items()}, flush=True)
    raise Captured

cfg = Path('/workspace/gru_alignment/GRU-N01_qf3bn2t1/npu.yaml')
assert hashlib.sha256(cfg.read_bytes()).hexdigest() == '26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
GRU_NPU.train_epoch = first
sys.argv = ['qrun', str(cfg)]
try:
    run()
except Captured:
    print('STOP_NO_UPDATE', flush=True)
