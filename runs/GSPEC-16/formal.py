import hashlib
import inspect
import sys
import time
from pathlib import Path

start = time.monotonic()
import torch
import torch_npu
from qlib.cli.run import run
from qlib.contrib.model import npu_rnn
from qlib.contrib.model.GRU_NPU import GRU_NPU

cfg = Path('/workspace/gru_alignment/GRU-N01_qf3bn2t1/npu.yaml')
def digest(data):
    return hashlib.sha256(data).hexdigest()

assert digest(cfg.read_bytes()) == '26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
assert digest(Path(inspect.getfile(GRU_NPU)).read_bytes()) == 'c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594'
from types import FunctionType, SimpleNamespace
from candidates import mixed_fused_layer
native = npu_rnn.gru_layer_forward
assert digest(Path(inspect.getfile(native)).read_bytes()) == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
calls = 0
phase = None
seen = set()
def project(x, weight, bias):
    permit = weight.shape[1] == 64
    torch.npu.matmul.allow_hf32 = permit
    key = (phase, tuple(x.shape), permit)
    if key not in seen:
        assert x.is_npu and x.dtype == torch.float32
        assert torch.npu.matmul.allow_hf32 == permit
        print('PROJECTION',key,flush=True)
        seen.add(key)
    return torch.nn.functional.linear(x, weight, bias)
mixed = FunctionType(native.__code__, dict(native.__globals__, F=SimpleNamespace(linear=project)))
def scoped(*args, **kwargs):
    global calls
    assert not torch.npu.matmul.allow_hf32
    try:
        calls += 1
        return mixed_fused_layer(*args, **kwargs) if phase == 'train' else mixed(*args, **kwargs)
    finally:
        torch.npu.matmul.allow_hf32 = False

def track(name, method):
    def wrapped(*args, **kwargs):
        global phase
        previous, phase = phase, name
        try:
            return method(*args, **kwargs)
        finally:
            phase = previous
    return wrapped

npu_rnn.gru_layer_forward = scoped
evaluation = GRU_NPU.test_epoch
eval_calls = 0
def test_epoch(*args, **kwargs):
    global eval_calls
    tag = 'train_eval' if eval_calls % 2 == 0 else 'valid'
    eval_calls += 1
    return track(tag, evaluation)(*args, **kwargs)
GRU_NPU.test_epoch = test_epoch
GRU_NPU.predict = track('predict', GRU_NPU.predict)
train = track("train", GRU_NPU.train_epoch)
def first_epoch(model, loader):
    net = model.GRU_model
    h = hashlib.sha256()
    for name, value in net.state_dict().items():
        h.update(name.encode() + bytes(1) + value.detach().cpu().numpy().tobytes())
    assert h.hexdigest() == 'b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
    opt = model.train_optimizer
    assert type(opt) is torch.optim.Adam and not opt.state
    def first_step(opt, args, kwargs):
        assert calls == 2 and not torch.npu.matmul.allow_hf32
        assert all(p.grad is not None and p.device.type == 'npu' and bool(torch.isfinite(p.grad).all()) for p in net.parameters())
        print('FIRST_UPDATE_IDENTITY_PASS', flush=True)
        assert all(bool(torch.isfinite(p).all()) for p in net.parameters())
        handle.remove()
    handle = opt.register_step_pre_hook(first_step)
    def after_step(opt, args, kwargs):
        assert all(p in opt.state and opt.state[p]['step'].item() == 1 for p in net.parameters())
        assert all(bool(torch.isfinite(opt.state[p]['exp_avg']).all()) and bool(torch.isfinite(opt.state[p]['exp_avg_sq']).all()) for p in net.parameters())
        print('FIRST_ADAM_PASS', flush=True)
        post_handle.remove()
    post_handle = opt.register_step_post_hook(after_step)
    def checked_batches():
        for i, batch in enumerate(loader):
            if i == 0:
                assert digest(batch[0][:,:,:-1].float().contiguous().numpy().tobytes()) == '598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
            yield batch
    GRU_NPU.train_epoch = train
    return train(model, checked_batches())

GRU_NPU.train_epoch = first_epoch
sys.argv = ['qrun', str(cfg)]
run()
print('COMPLETE', time.monotonic()-start, torch.npu.max_memory_allocated(), flush=True)
