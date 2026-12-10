"""One ALSTM batch, two paired cell boundaries, independently reconstructed on each host."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from qlib.contrib.model import pytorch_alstm_ts as mod

A100 = os.environ.get('ALSTM_PAIR_SIDE') == 'a100'
CASES = ((0, 1), (1, 19))
NAMES = ('Y', 'workspace', 'dI', 'dG', 'dHprev', 'db_input', 'db_recurrent')
INITIAL = '2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
BATCH = ('4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400',
         'e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def finger(t):
    return sha(t.detach().cpu().contiguous().numpy().tobytes())


def common_operands(model, batch, weight):
    original = model.ALSTM_model
    parts = {k: {n:[str(t.dtype), list(t.shape), finger(t)] for n,t in items}
             for k,items in [('parameters', original.named_parameters()), ('buffers', original.named_buffers())]}
    assert sha(json.dumps(parts, sort_keys=True).encode()) == INITIAL
    assert tuple(map(finger, (batch, weight))) == BATCH and model.seed == 20261123
    # An independent CPU reconstruction defines common operands. It is never scored as a reference.
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    net = deepcopy(original).cpu().double().train()
    rnn = net.rnn
    assert rnn.dropout == 0 and rnn.num_layers == 2
    owned = {}

    def recurrent(z, *, length_only):
        final = []
        for layer in range(2):
            wi, wh, bi, bh = [getattr(rnn, f'{k}_l{layer}')
                               for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
            h = z.new_zeros(z.shape[0], 64)
            seq = []
            for step, i in enumerate(F.linear(z, wi).unbind(1)):
                g = F.linear(h, wh)
                a, b, c = (i + bi).chunk(3, dim=1)
                d, e, f = (g + bh).chunk(3, dim=1)
                r = (a+d).sigmoid()
                u = (b+e).sigmoid()
                n = (c+r*f).tanh()
                new_h = (1-u)*n + u*h
                if (layer, step) in CASES:
                    owned[(layer, step)] = ((i, g, h, bi, bh), new_h)
                h = new_h
                seq.append(h)
            z = torch.stack(seq, dim=1)
            final.append(h)
        return z if length_only else (z, torch.stack(final))

    if A100:
        rnn.forward = lambda z: recurrent(z, length_only=False)
        pred = net(batch[:, :, :-1].double())
    else:
        from qlib.contrib.model import pytorch_alstm_ts as npu_model
        old = npu_model.rnn_forward
        try:
            npu_model.rnn_forward = lambda _, z: recurrent(z, length_only=True)
            pred = net(batch[:, :, :-1].double())
        finally:
            npu_model.rnn_forward = old
    loss = model.loss_fn(pred, batch[:, -1, -1], weight)
    upstream = torch.autograd.grad(loss, tuple(owned[k][1] for k in CASES))
    return {k: [t.detach().float().contiguous() for t in (*owned[k][0], u)]
            for k,u in zip(CASES, upstream)}


def execute(values, cell=None):
    leaves = tuple(t.detach().requires_grad_() for t in values[:5])
    if cell is None:
        y, workspace = torch.ops.aten._thnn_fused_gru_cell(*leaves)
    else:
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t),t)[1], lambda t:t):
            saved = []
            y = cell.AlignedGRUCell.apply(*leaves)
        workspace, = saved
    return dict(zip(NAMES, (y, workspace, *torch.autograd.grad(y, leaves, values[5]))))


def pack(tensors):
    result = {}
    for name, t in tensors.items():
        if t is None:
            continue
        flat = t.detach().cpu().contiguous().view(-1)
        assert flat.isfinite().all()
        idx = torch.linspace(0, len(flat)-1, 32, dtype=torch.long)
        result[name] = dict(sha=finger(flat),points=flat[idx].tolist(),shape=list(t.shape))
    return result


class Done(Exception):
    pass


def run(model, loader):
    data, weight = next(iter(loader))
    cell = None
    if not A100:
        path = Path(os.environ['ALIGNED_GRU_DIR']) / 'cell.py'
        assert sha(path.read_bytes()) == 'f8ec6b79f6b6a4a505f2f7a4e7ea006bd64638726b071b863e280f9edd0bd72e'
        spec = importlib.util.spec_from_file_location('shared_aligned_gru', path)
        cell = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cell)
    for (layer, step), operands in common_operands(model,data,weight).items():
        values = [t.to(model.device) for t in operands]
        assert [finger(t) for t in values] == [finger(t) for t in operands]
        row = dict(layer=layer, step=step, inputs=[finger(t) for t in values])
        if A100:
            from torch.profiler import profile,ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
                native = execute(values)
                torch.cuda.synchronize()
            symbols = sorted({e.name for e in p.events() if str(e.device_type).endswith('.CUDA')})
            assert all(any(key in symbol for symbol in symbols)
                       for key in ('gru_cell_forward','gru_cell_backward')), symbols
            assert native['workspace'].shape == (800,320)
            row.update(role='A100_ATen', kernels=symbols, outputs=pack(native))
        else:
            assert not torch.npu.matmul.allow_hf32
            row.update(role='950PR', mature=pack(execute(values)), aligned=pack(execute(values, cell)))
        print('ALSTM_NATIVE_PAIR',json.dumps(row),flush=True)
    raise Done


def main():
    if A100:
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
        cfg = YAML(typ='safe',pure=True).load(file.read_text())
        qlib.init(**cfg['qlib_init'])
        model = init_instance_by_config(cfg['task']['model'])
        dataset = init_instance_by_config(cfg['task']['dataset'])
        model.train_epoch = lambda loader: run(model, loader)
        model.fit(dataset)
    else:
        import sys
        import torch_npu
        from qlib.cli import run as cli
        cfg = Path('/workspace/alstm_B_five_20261125/seeded.yaml')
        assert sha(cfg.read_bytes()) == '5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
        assert sha(Path(mod.__file__).read_bytes()) == '24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
        mod.ALSTM.train_epoch = run
        sys.argv = ['qrun',str(cfg)]
        cli.run()


if __name__ == '__main__':
    try:
        main()
    except Done:
        print('ALSTM_NATIVE_PAIR_DONE_NO_UPDATE',flush=True)
    else:
        raise RuntimeError('First batch boundary missing')
