"""ALSTM real first two batches: baseline, mature fused control and shared Ascend C."""
from contextlib import contextmanager
from copy import deepcopy
import json
import statistics
import time

from shared_cell import (
    CFG, F, NATIVE, StopBeforeUpdate, cli, fingerprint, model_module, npu_rnn,
    sha, shared_primitive, sys, torch,
)
from first_layer import input_projection_only

# Standalone process; the production implementation is never edited.
assert sha(open(first_layer_path := 'first_layer.py', 'rb').read()) == (
    '36de0397a4bcc0c418626f508eb05af73776164066e5760bd7a27a4ab22748fe'
)


@contextmanager
def path(net, arm, observe=None):
    matmul = torch.npu.matmul
    assert not matmul.allow_hf32
    if arm == 'mspec07':
        with input_projection_only(npu_rnn, net.rnn, matmul):
            actual = npu_rnn.gru_layer_forward

            def tap(*args):
                out = actual(*args)
                if observe is not None:
                    observe(out, args[0])
                return out

            try:
                if observe is not None:
                    npu_rnn.gru_layer_forward = tap
                yield
            finally:
                npu_rnn.gru_layer_forward = actual
        return

    cell = torch.ops.aten._thnn_fused_gru_cell if arm == 'aten' else ALIGNED

    def fused(x, wi, wh, bi, bh):
        assert x.shape == (800, 20, 64)
        if wi is net.rnn.weight_ih_l0:
            try:
                matmul.allow_hf32 = True
                gates = F.linear(x, wi)
            finally:
                matmul.allow_hf32 = False
        else:
            assert wi is net.rnn.weight_ih_l1
            gates = F.linear(x, wi)
        h = x.new_zeros(x.shape[0], 64)
        seq = []
        for g in gates.unbind(1):
            h, _ = cell(g, F.linear(h, wh), h, bi, bh)
            seq.append(h)
        out = torch.stack(seq, dim=1)
        if observe is not None:
            observe(out, x)
        return out

    npu_rnn.gru_layer_forward = fused
    try:
        yield
    finally:
        npu_rnn.gru_layer_forward = NATIVE
        assert not matmul.allow_hf32


def stats(actual, reference):
    assert actual.shape == reference.shape
    difference = (actual.double() - reference.double()).abs().flatten()
    rms = difference.square().mean().sqrt().item()
    ref_rms = reference.double().square().mean().sqrt().item()
    return dict(max=difference.max().item(), mae=difference.mean().item(), rms=rms,
                relative_rms=rms/ref_rms if ref_rms else None,
                p99=torch.quantile(difference, .99).item(),
                candidate_sha=fingerprint(actual), reference_sha=fingerprint(reference))


def capture_cpu(t):
    return t.detach().cpu().clone()


def snapshot(net, opt, traces, values):
    for name, value in traces.items():
        values[name] = capture_cpu(value)
        if value.grad is not None:
            values[f'grad.{name}'] = capture_cpu(value.grad)
    for name, p in net.named_parameters():
        values[f'param.{name}'] = capture_cpu(p)
        state = opt.state[p]
        for key in ('exp_avg', 'exp_avg_sq', 'step'):
            values[f'adam.{key}.{name}'] = capture_cpu(state[key])
    assert len(opt.state) == 15
    assert all(v.isfinite().all().item() for v in values.values())
    return values


def full_step(model, net, opt, batch, arm, *, audit):
    data, w = batch
    x, y = data[:, :, :-1], data[:, -1, -1]
    layers, traces, handles, values = [], {}, [], {}

    def keep(name, value):
        if value.requires_grad:
            value.retain_grad()
        traces[name] = value

    def layer(out, inp):
        idx = len(layers)
        layers.append(out)
        keep(f'gru{idx}.input', inp)
        keep(f'gru{idx}.H', out)

    if audit:
        for label, module in [('linear', net.net.fc_in), ('tanh', net.net.act),
                              ('attention', net.att_net), ('readout', net.fc_out)]:
            handles.append(module.register_forward_hook(
                lambda m, i, o, name=label: keep(name, o)))
    net.train()
    torch.npu.synchronize()
    start = time.perf_counter()
    try:
        with path(net, arm, layer if audit else None):
            pred = net(x.float())
            loss = model.loss_fn(pred, y, w)
            opt.zero_grad()
            assert not torch.npu.matmul.allow_hf32
            loss.backward()
            assert not torch.npu.matmul.allow_hf32
            if audit:
                values.update({f'grad.before.{k}': capture_cpu(p.grad) for k,p in net.named_parameters()})
            torch.nn.utils.clip_grad_value_(net.parameters(), 3.)
            if audit:
                values.update({f'grad.after.{k}': capture_cpu(p.grad) for k,p in net.named_parameters()})
            opt.step()
        torch.npu.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if audit:
            assert len(layers) == 2 and len(values) == 30
            values.update(loss=capture_cpu(loss), prediction=capture_cpu(pred))
            return snapshot(net, opt, traces, values)
        return elapsed
    finally:
        for handle in handles:
            handle.remove()


def run_batch(model, loader):
    iterator = iter(loader)
    batches = [next(iterator), next(iterator)]
    del iterator
    batch_sha = [[fingerprint(t) for t in batch] for batch in batches]
    assert batch_sha[0] == [
        '4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400',
        'e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c',
    ]
    initial = model.ALSTM_model
    optimizer = model.train_optimizer
    assert model.seed == 20261123 and type(optimizer) is torch.optim.Adam and not optimizer.state
    assert isinstance(initial.rnn, torch.nn.GRU) and initial.rnn.num_layers == 2
    parts = {k: {n:[str(t.dtype), list(t.shape), fingerprint(t)] for n,t in items}
             for k,items in [('parameters', initial.named_parameters()), ('buffers', initial.named_buffers())]}
    state_sha = sha(json.dumps(parts, sort_keys=True).encode())
    assert state_sha == '2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    dev_batches = [tuple(t.to(model.device) for t in batch) for batch in batches]
    rng = torch.get_rng_state(), torch.npu.get_rng_state(model.device)
    arms = ('mspec07', 'aten', 'aligned')

    def fresh():
        net = deepcopy(initial)
        return net, torch.optim.Adam(net.parameters(), **optimizer.defaults)

    def reset_rng():
        torch.set_rng_state(rng[0])
        torch.npu.set_rng_state(rng[1], model.device)

    history = {}
    for arm in arms:
        reset_rng()
        net, opt = fresh()
        history[arm] = []
        for step, batch in enumerate(dev_batches, 1):
            row = full_step(model, net, opt, batch, arm, audit=True)
            assert all(row[k].item() == step for k in row if k.startswith('adam.step.'))
            row['rng.cpu'] = torch.get_rng_state().cpu().clone()
            row['rng.npu'] = torch.npu.get_rng_state(model.device).cpu().clone()
            history[arm].append(row)

    torch.set_num_threads(1)
    comparison = {}
    for candidate, reference in [('aligned','mspec07'), ('aten','mspec07'), ('aligned','aten')]:
        result = []
        for left, right in zip(history[candidate], history[reference]):
            assert left.keys() == right.keys()
            row = {name: stats(left[name], right[name]) for name in left if not name.startswith('rng.')}
            row['rng_equal'] = {key: torch.equal(left[key], right[key]) for key in left if key.startswith('rng.')}
            row['loss_values'] = [left['loss'].item(), right['loss'].item()]
            result.append(row)
        comparison[f'{candidate}_vs_{reference}'] = result

    timings = {arm: [] for arm in arms}
    for repeat in range(6):
        for prep in range(len(arms)):
            arm = arms[(prep+repeat) % len(arms)]
            net, opt = fresh()
            reset_rng()
            # First update primes Adam; time the real second batch with existing state.
            full_step(model, net, opt, dev_batches[0], arm, audit=False)
            second = full_step(model, net, opt, dev_batches[1], arm, audit=False)
            if repeat:
                timings[arm].append(second)
    assert not optimizer.state and not torch.npu.matmul.allow_hf32
    print('SYSTEM_STEP_RESULT', json.dumps(dict(
        init=state_sha, batch_sha=batch_sha, comparison=comparison, timing_second_ms=timings,
        median_second_ms={k: statistics.median(v) for k,v in timings.items()},
        isolated_steps_per_audit_arm=2, production_optimizer_updates=0,
    )), flush=True)
    raise StopBeforeUpdate()


if __name__ == '__main__':
    assert sha(CFG.read_bytes()) == '5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
    from pathlib import Path
    assert sha(Path(model_module.__file__).read_bytes()) == '24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
    assert sha(Path(npu_rnn.__file__).read_bytes()) == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    ALIGNED = shared_primitive()
    assert ALIGNED is not torch.ops.aten._thnn_fused_gru_cell
    model_module.ALSTM.train_epoch = run_batch
    sys.argv = ['qrun', str(CFG)]
    try:
        cli.run()
    except StopBeforeUpdate:
        print('STOP_AFTER_ISOLATED_STEPS', flush=True)
    else:
        raise RuntimeError('First-epoch interception did not occur')
