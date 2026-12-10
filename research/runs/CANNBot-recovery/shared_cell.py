"""Compare the existing GRU fused primitive with ALSTM's decomposed layer on one real batch."""
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch_npu
from torch.nn import functional as F
from qlib.cli import run as cli
from qlib.contrib.model import npu_rnn, pytorch_alstm_ts as model_module

CFG = Path('/workspace/alstm_B_five_20261125/seeded.yaml')
NATIVE = npu_rnn.gru_layer_forward
FUSED_CELL = torch.ops.aten._thnn_fused_gru_cell
NAMES = ('X', 'weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(tensor):
    return sha(tensor.detach().cpu().contiguous().numpy().tobytes())


def shared_primitive():
    root = os.environ.get('ALIGNED_GRU_DIR')
    if root is None:
        return FUSED_CELL
    source = Path(root) / 'cell.py'
    assert sha(source.read_bytes()) == 'f8ec6b79f6b6a4a505f2f7a4e7ea006bd64638726b071b863e280f9edd0bd72e'
    spec = importlib.util.spec_from_file_location('shared_aligned_gru', source)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)

    def invoke(*args):
        return lib.AlignedGRUCell.apply(*args), None

    return invoke


def fused_layer(x, wi, wh, bi, bh, workspaces=None):
    # Same ATen primitive/argument contract as GRU Acceleration/candidates.py.
    # Keep ALSTM's native projection permissions instead of GRU's policy.
    h = x.new_zeros(x.shape[0], wh.shape[1])
    sequence = []
    for gates in F.linear(x, wi).unbind(1):
        h, workspace = FUSED_CELL(gates, F.linear(h, wh), h, bi, bh)
        if workspaces is not None:
            workspaces.append(workspace)
        sequence.append(h)
    return torch.stack(sequence, dim=1)


def diff(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    error = a - b
    rms = error.square().mean().sqrt().item()
    base = b.square().mean().sqrt().item()
    return dict(rms=rms, max=error.abs().max().item(), relative_rms=rms / base if base else None)


def finite(tensor):
    return bool(tensor.detach().cpu().isfinite().all())


def paired(layer, args, upstream, *, workspace=False):
    operands = tuple(value.detach().requires_grad_() for value in args)
    workspaces = [] if workspace else None
    saved = Counter()
    saved_workspace = []

    def pack(tensor):
        saved[(tuple(tensor.shape), str(tensor.dtype))] += 1
        if workspace and tuple(tensor.shape) == (operands[0].shape[0], 5 * operands[0].shape[2]):
            saved_workspace.append(tensor)
        return tensor

    sync = torch.npu.synchronize if operands[0].device.type == 'npu' else lambda: None
    sync()
    start = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        out = layer(*operands, workspaces) if workspace else layer(*operands)
        sync()
        end_forward = time.perf_counter()
        grads = torch.autograd.grad(out, operands, upstream)
        sync()
    end = time.perf_counter()
    info = dict(forward_ms=(end_forward - start) * 1000, vjp_ms=(end - end_forward) * 1000)
    if workspace:
        returned = [x for x in workspaces if x is not None]
        ranges = Counter((tuple(x.shape), str(x.dtype)) for x in returned)
        info['workspace_none_count'] = len(workspaces) - len(returned)
        info['workspace'] = [[shape, dtype, count] for (shape, dtype), count in ranges.items()]
        info['saved_workspace'] = [[shape, dtype, saved[(shape, dtype)]] for shape, dtype in ranges]
        info['workspace_finite'] = all(finite(t) for t in returned) if returned else None
        info['autograd_saved'] = [[shape, dtype, count] for (shape, dtype), count in saved.items()]
        info['shared_saved_workspace_count'] = len(saved_workspace)
        info['shared_saved_workspace_finite'] = all(finite(t) for t in saved_workspace) if saved_workspace else None
        if saved_workspace:
            info['shared_saved_workspace_step1_sha'] = fingerprint(saved_workspace[1])
    return (out, *grads), info


def run_batch(model, loader):
    batch, weight = next(iter(loader))
    assert [fingerprint(v) for v in (batch, weight)] == [
        '4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400',
        'e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c',
    ]
    net = model.ALSTM_model
    initial = {
        group: {name: [str(value.dtype), list(value.shape), fingerprint(value)] for name, value in seq}
        for group, seq in [('parameters', net.named_parameters()), ('buffers', net.named_buffers())]
    }
    init_sha = sha(json.dumps(initial, sort_keys=True).encode())
    assert init_sha == '2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    assert not torch.npu.matmul.allow_hf32 and not model.train_optimizer.state
    data, weight = batch.to(model.device), weight.to(model.device)
    x, y = data[:, :, :-1].float(), data[:, -1, -1]
    layers = []

    def tap(*args):
        hidden = NATIVE(*args)
        layers.append((args, hidden))
        return hidden

    def network_pass(layer):
        npu_rnn.gru_layer_forward = layer
        try:
            prediction = net(x)
            loss = model.loss_fn(prediction, y, weight)
            return prediction, loss
        finally:
            npu_rnn.gru_layer_forward = NATIVE

    original, original_loss = network_pass(tap)
    assert len(layers) == 2
    params = dict(net.named_parameters())
    up = torch.autograd.grad(original_loss, tuple(h for _, h in layers), retain_graph=True)
    original_grads = torch.autograd.grad(original_loss, tuple(params.values()))
    trial, trial_loss = network_pass(fused_layer)
    trial_grads = torch.autograd.grad(trial_loss, tuple(params.values()))
    result = dict(
        initial=init_sha, torch=torch.__version__, torch_npu=torch_npu.__version__,
        hf32=torch.npu.matmul.allow_hf32, update_count=0,
        aligned_gru_dir=os.environ.get('ALIGNED_GRU_DIR'),
        network=dict(
            loss=[original_loss.item(), trial_loss.item()], prediction=diff(trial, original),
            grads={name: diff(a, b) for name, a, b in zip(params, trial_grads, original_grads)},
            all_finite=all(finite(t) for t in (*original_grads, *trial_grads, original, trial)),
        ),
        layers=[],
    )
    torch.set_num_threads(1)
    for (args, hidden), upstream in zip(layers, up):
        assert tuple(args[0].shape) == tuple(hidden.shape) == tuple(upstream.shape) == (800, 20, 64)
        assert all(t.dtype == torch.float32 for t in (*args, upstream))
        cpu_args = tuple(t.detach().cpu().double() for t in args)
        reference, _ = paired(NATIVE, cpu_args, upstream.detach().cpu().double())
        native, _ = paired(NATIVE, args, upstream)
        fused, saved = paired(fused_layer, args, upstream, workspace=True)
        timing = {'decomposed': [], 'fused': []}
        for rep in range(9):
            methods = [('decomposed', NATIVE), ('fused', fused_layer)]
            if rep % 2:
                methods.reverse()
            for name, method in methods:
                _, sample = paired(method, args, upstream)
                if rep >= 2:
                    timing[name].append(sample)
        keys = ('H', *NAMES)
        result['layers'].append(dict(
            input_sha=fingerprint(args[0]), upstream_sha=fingerprint(upstream),
            shape=list(args[0].shape), upstream_rms=upstream.detach().cpu().double().square().mean().sqrt().item(),
            fused_to_decomposed={k: diff(a, b) for k, a, b in zip(keys, fused, native)},
            fused_to_fp64={k: diff(a, b) for k, a, b in zip(keys, fused, reference)},
            decomposed_to_fp64={k: diff(a, b) for k, a, b in zip(keys, native, reference)},
            finite=all(finite(t) for t in (*fused, *native)),
            max_difference_with_actual_sequence=diff(native[0], hidden)['max'],
            saved=saved, timing_samples=timing,
            timing_median_ms={
                name: {key: statistics.median(s[key] for s in samples) for key in samples[0]}
                for name, samples in timing.items()
            },
        ))
    assert not model.train_optimizer.state and not torch.npu.matmul.allow_hf32
    print('SHARED_CELL_RESULT', json.dumps(result), flush=True)
    raise StopBeforeUpdate()


class StopBeforeUpdate(Exception):
    pass


if __name__ == '__main__':
    assert sha(CFG.read_bytes()) == '5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
    assert sha(Path(model_module.__file__).read_bytes()) == '24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
    assert sha(Path(npu_rnn.__file__).read_bytes()) == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    FUSED_CELL = shared_primitive()
    model_module.ALSTM.train_epoch = run_batch
    sys.argv = ['qrun', str(CFG)]
    try:
        cli.run()
    except StopBeforeUpdate:
        print('STOP_BEFORE_UPDATE', flush=True)
    else:
        raise RuntimeError('First-batch interception did not occur')
