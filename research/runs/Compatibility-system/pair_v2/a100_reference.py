from copy import deepcopy
import hashlib, json, os, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from qlib.contrib.model import pytorch_alstm_ts as mod
core=sys.modules[__name__]
assert os.environ.get('MODEL_DEVICE_QUEUE_OWNER') == 'ALSTM'
CASES = ((0, 1), (1, 19))
NAMES = ('Y', 'workspace', 'dI', 'dG', 'dHprev', 'db_input', 'db_recurrent')
INITIAL = '2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
BATCH = ('4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400', 'e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def finger(t):
    return sha(t.detach().cpu().contiguous().numpy().tobytes())

def common_operands(model, batch, weight):
    original = model.ALSTM_model
    parts = {k: {n: [str(t.dtype), list(t.shape), finger(t)] for (n, t) in items} for (k, items) in [('parameters', original.named_parameters()), ('buffers', original.named_buffers())]}
    assert sha(json.dumps(parts, sort_keys=True).encode()) == INITIAL
    assert tuple(map(finger, (batch, weight))) == BATCH and model.seed == 20261123
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    net = deepcopy(original).cpu().double().train()
    rnn = net.rnn
    assert rnn.dropout == 0 and rnn.num_layers == 2
    owned = {}

    def recurrent(z, *, length_only):
        final = []
        for layer in range(2):
            (wi, wh, bi, bh) = [getattr(rnn, f'{k}_l{layer}') for k in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')]
            h = z.new_zeros(z.shape[0], 64)
            seq = []
            for (step, i) in enumerate(F.linear(z, wi).unbind(1)):
                g = F.linear(h, wh)
                (a, b, c) = (i + bi).chunk(3, dim=1)
                (d, e, f) = (g + bh).chunk(3, dim=1)
                r = (a + d).sigmoid()
                u = (b + e).sigmoid()
                n = (c + r * f).tanh()
                new_h = (1 - u) * n + u * h
                if (layer, step) in CASES:
                    owned[layer, step] = ((i, g, h, bi, bh), new_h)
                h = new_h
                seq.append(h)
            z = torch.stack(seq, dim=1)
            final.append(h)
        return z if length_only else (z, torch.stack(final))
    rnn.forward = lambda z: recurrent(z, length_only=False)
    pred = net(batch[:, :, :-1].double())
    loss = model.loss_fn(pred, batch[:, -1, -1], weight)
    upstream = torch.autograd.grad(loss, tuple((owned[k][1] for k in CASES)))
    return {k: [t.detach().float().contiguous() for t in (*owned[k][0], u)] for (k, u) in zip(CASES, upstream)}

def execute(values, cell=None):
    leaves = tuple((t.detach().requires_grad_() for t in values[:5]))
    if cell is None:
        (y, workspace) = torch.ops.aten._thnn_fused_gru_cell(*leaves)
    else:
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t), t)[1], lambda t: t):
            saved = []
            y = cell.AlignedGRUCell.apply(*leaves)
        (workspace,) = saved
    return dict(zip(NAMES, (y, workspace, *torch.autograd.grad(y, leaves, values[5]))))

def pack(tensors):
    result = {}
    for (name, t) in tensors.items():
        if t is None:
            continue
        flat = t.detach().cpu().contiguous().view(-1)
        assert flat.isfinite().all()
        idx = torch.linspace(0, len(flat) - 1, 32, dtype=torch.long)
        result[name] = dict(sha=finger(flat), points=flat[idx].tolist(), shape=list(t.shape))
    return result

class Done(Exception):
    pass

def main():
    import qlib
    from qlib.utils import init_instance_by_config
    from ruamel.yaml import YAML
    file = Path('/home/h60072769/alstm_phase2_evidence/native_seed_20261123/seeded.yaml')
    assert sha(file.read_bytes()) == 'e9acbd1e3b9e9061df13b9e90ce51ce456adaaed1a973dd42945a849c8060bb4'
    assert sha(Path(mod.__file__).read_bytes()) == '74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362'
    assert torch.__version__ == '2.10.0a0+b4e4ee81d3.nv25.12' and torch.backends.cudnn.version() == 91700
    assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = YAML(typ='safe', pure=True).load(file.read_text())
    qlib.init(**cfg['qlib_init'])
    model = init_instance_by_config(cfg['task']['model'])
    dataset = init_instance_by_config(cfg['task']['dataset'])
    model.train_epoch = lambda loader: run(model, loader)
    model.fit(dataset)

def run(model, loader):
    (data, weight) = next(iter(loader))
    for ((layer, step), args) in core.common_operands(model, data, weight).items():
        x = [t.to(model.device) for t in args]
        assert all((t.is_contiguous() and t.dtype == torch.float32 for t in x))
        hashes = list(map(core.finger, x))
        assert hashes == list(map(core.finger, args))
        row = dict(layer=layer, step=step, inputs=hashes, layout=[dict(dtype=str(t.dtype), shape=list(t.shape), stride=list(t.stride())) for t in x], coordinate_rule='linspace-integer-32-row-major-v1')
        from torch.profiler import profile, ProfilerActivity
        core.execute(x)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            y = core.execute(x)
            torch.cuda.synchronize()
        symbols = sorted({e.name for e in prof.events() if str(e.device_type).endswith('.CUDA') and ('gru_cell_' in e.name or 'reduce' in e.name)})
        assert all((any((key in s for s in symbols)) for key in ('gru_cell_forward', 'gru_cell_backward')))
        assert y['workspace'].shape == (800, 320)
        assert all((t.is_cuda and t.dtype == torch.float32 for t in y.values()))
        row.update(role='A100_ATen', kernels=symbols, outputs=core.pack(y), device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), tf32=[torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32])
        print('ALSTM_NATIVE_PAIR', json.dumps(row, separators=(',', ':')), flush=True)
    raise core.Done
try:
    main()
except Done:
    print('ALSTM_NATIVE_PAIR_DONE_NO_UPDATE',flush=True)
else:
    raise RuntimeError('First batch boundary missing')
