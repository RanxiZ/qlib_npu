"""Run only the revised cell boundary or the existing two-update ALSTM audit."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

from identity import digest, fail_if, read_revision

HERE = Path(__file__).resolve().parent


def load_cell(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired(core, model, loader, cell, metadata):
    data, weight = next(iter(loader))
    contract = json.loads((HERE/'host_contract.json').read_text())
    torch = core.torch
    assert not torch.npu.matmul.allow_hf32
    for (layer, step), args in core.common_operands(model, data, weight).items():
        x = [t.to(model.device) for t in args]
        hashes = list(map(core.finger,x))
        layout = [dict(dtype=str(t.dtype),shape=list(t.shape),stride=list(t.stride())) for t in x]
        expected = contract['pairs'][f'{layer}:{step}']
        if hashes != expected['inputs'] or layout != expected['layout']:
            raise ValueError('frozen six operands or layout mismatch')
        outputs = core.pack(core.execute(x,cell))
        if set(outputs) != set(core.NAMES):
            raise ValueError('incomplete output, workspace or five gradients')
        timings = []
        for i in range(7):
            torch.npu.synchronize()
            started = time.perf_counter()
            core.execute(x,cell)
            torch.npu.synchronize()
            if i>=2:
                timings.append((time.perf_counter()-started)*1e6)
        print('ALSTM_NATIVE_PAIR',json.dumps(dict(
            layer=layer,step=step,inputs=hashes,layout=layout,role='950PR',
            coordinate_rule='linspace-integer-32-row-major-v1',revised=outputs,
            revision=metadata,cell_samples_us=timings,synchronized_cell_us=statistics.median(timings)
        ),separators=(',',':')),flush=True)
    raise core.Done


@contextmanager
def step_cell(step, cell):
    original, old = step.path, step.ALIGNED

    def revised(*args):
        return cell.AlignedGRUCell.apply(*args),None

    @contextmanager
    def route(net, arm, observe=None):
        step.ALIGNED = revised if arm=='revised' else old
        try:
            with original(net,'aligned' if arm=='revised' else arm,observe):
                yield
        finally:
            step.ALIGNED = old

    step.path = route
    try:
        yield
    finally:
        step.path = original


def system_run(step, model, loader, meta):
    torch = step.torch
    expected = json.loads((HERE/'host_contract.json').read_text())['system']
    it = iter(loader)
    batches = [next(it),next(it)]
    del it
    batch_sha = [[step.fingerprint(t) for t in b] for b in batches]
    initial, original_opt = model.ALSTM_model,model.train_optimizer
    parts = {k:{n:[str(v.dtype),list(v.shape),step.fingerprint(v)] for n,v in seq}
             for k,seq in [('parameters',initial.named_parameters()),('buffers',initial.named_buffers())]}
    state_sha = step.sha(json.dumps(parts,sort_keys=True).encode())
    if batch_sha!=expected['batch_sha'] or state_sha!=expected['init']:
        raise ValueError('real consecutive batches or common starting state changed')
    assert model.seed==20261123 and type(original_opt) is torch.optim.Adam and not original_opt.state
    assert initial.rnn.num_layers==2
    batches = [tuple(v.to(model.device) for v in batch) for batch in batches]
    cpu_rng,npu_rng = torch.get_rng_state(),torch.npu.get_rng_state(model.device)

    def fresh():
        net = deepcopy(initial)
        opt = torch.optim.Adam(net.parameters(),**original_opt.defaults)
        torch.set_rng_state(cpu_rng)
        torch.npu.set_rng_state(npu_rng,model.device)
        return net,opt

    arms = ('mspec07','aten','aligned','revised')
    results = {}
    for arm in arms:
        net,opt = fresh()
        results[arm] = []
        for index,batch in enumerate(batches,1):
            values = step.full_step(model,net,opt,batch,arm,audit=True)
            updates = [v.item() for k,v in values.items() if k.startswith('adam.step.')]
            if len(updates)!=15 or any(v!=index for v in updates):
                raise ValueError('incomplete Adam updates')
            results[arm].append((values,torch.get_rng_state().cpu(),torch.npu.get_rng_state(model.device).cpu()))

    torch.set_num_threads(1)
    comparisons = {}
    for arm in arms[:-1]:
        comparisons[arm] = []
        for (a,ac,an),(b,bc,bn) in zip(results['revised'],results[arm]):
            assert a.keys()==b.keys()
            comparisons[arm].append(dict(
                metrics={k:step.stats(a[k],b[k]) for k in a},
                loss_values=[a['loss'].item(),b['loss'].item()],
                rng_equal={'cpu':torch.equal(ac,bc),'npu':torch.equal(an,bn)}))
    # Rotate order and time the second real batch after priming Adam.
    timings = {name:[] for name in arms}
    for rep in range(6):
        for arm in arms[rep%4:]+arms[:rep%4]:
            net,opt = fresh()
            step.full_step(model,net,opt,batches[0],arm,audit=False)
            elapsed = step.full_step(model,net,opt,batches[1],arm,audit=False)
            if rep:
                timings[arm].append(elapsed)
    assert not original_opt.state and not torch.npu.matmul.allow_hf32
    print('SYSTEM_STEP_RESULT',json.dumps(dict(
        revision=meta,init=state_sha,batch_sha=batch_sha,comparisons=comparisons,
        timing_second_ms=timings,median_second_ms={n:statistics.median(v) for n,v in timings.items()},
        production_optimizer_updates=0,isolated_steps_per_arm=2,
    )),flush=True)
    raise step.StopBeforeUpdate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('pair','system'))
    parser.add_argument('manifest',type=Path)
    parser.add_argument('manifest_sha')
    args = parser.parse_args()
    if os.environ.get('MODEL_DEVICE_QUEUE_OWNER')!='ALSTM':
        raise SystemExit('ALSTM shared FIFO lease required')
    manifest = read_revision(args.manifest,args.manifest_sha)
    meta = dict(version=manifest['version'],manifest_sha=args.manifest_sha)
    from qlib.contrib.model import npu_rnn
    fail_if(digest(Path(npu_rnn.__file__))!='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb',
            'ALSTM npu_rnn runtime changed')
    cell = load_cell(args.manifest.parent/manifest['wrapper'],'shared_gru_revision')
    if args.stage=='pair':
        import native_pair as core
        assert not core.A100
        core.run = lambda model,loader: paired(core,model,loader,cell,meta)
        try:
            core.main()
        except core.Done:
            print('ALSTM_NATIVE_PAIR_DONE_NO_UPDATE',flush=True)
            return
    else:
        import train_step as step
        assert step.sha(step.CFG.read_bytes())=='5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
        assert step.sha(Path(step.model_module.__file__).read_bytes())=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
        old_root = Path(os.environ['ALIGNED_GRU_DIR'])
        fail_if(digest(old_root/'libaligned_gru.so')!='9eb9bc913598069fb79db41e4f4d7a5e0d475f74cebe981e79b3da464cd1f0bc',
                'old shared library does not match the archived baseline')
        step.ALIGNED = step.shared_primitive()
        step.model_module.ALSTM.train_epoch = lambda model,loader: system_run(step,model,loader,meta)
        sys.argv = ['qrun',str(step.CFG)]
        with step_cell(step,cell):
            try:
                step.cli.run()
            except step.StopBeforeUpdate:
                print('STOP_AFTER_ISOLATED_STEPS',flush=True)
                return
    raise RuntimeError('bounded probe interception failed')


if __name__=='__main__':
    main()
