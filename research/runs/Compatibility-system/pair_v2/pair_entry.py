"""Protocol v2: native cell reference and comparable ALSTM boundary receipts."""
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import native_pair as core


def mspec07_cell(values):
    """Layer's split-bias pointwise rule on already materialized I/G."""
    i, g, h, bi, bh = (value.detach().requires_grad_() for value in values[:5])
    x = i + bi
    recurrent = g + bh
    # The original layer uses slices rather than chunk for gate extraction.
    width = 64
    r = (x[:, :width] + recurrent[:, :width]).sigmoid()
    z = (x[:, width:2*width] + recurrent[:, width:2*width]).sigmoid()
    n = (x[:, 2*width:] + r * recurrent[:, 2*width:]).tanh()
    y = (1-z)*n + z*h
    grads = torch.autograd.grad(y, (i, g, h, bi, bh), values[5])
    return dict(zip(core.NAMES, (y, None, *grads)))


def library():
    source = Path(os.environ['ALIGNED_GRU_DIR']) / 'cell.py'
    assert core.sha(source.read_bytes()) == 'f8ec6b79f6b6a4a505f2f7a4e7ea006bd64638726b071b863e280f9edd0bd72e'
    spec = importlib.util.spec_from_file_location('aligned_gru', source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(model, loader):
    data, weight = next(iter(loader))
    if not core.A100:
        expected = json.loads(Path(__file__).with_name('expected_npu.json').read_text())
        cell = library()
        assert not torch.npu.matmul.allow_hf32
    for (layer, step), args in core.common_operands(model, data, weight).items():
        x = [t.to(model.device) for t in args]
        assert all(t.is_contiguous() and t.dtype == torch.float32 for t in x)
        hashes = list(map(core.finger, x))
        assert hashes == list(map(core.finger, args))
        row = dict(layer=layer, step=step, inputs=hashes,
                   layout=[dict(dtype=str(t.dtype), shape=list(t.shape), stride=list(t.stride())) for t in x],
                   coordinate_rule='linspace-integer-32-row-major-v1')
        if core.A100:
            from torch.profiler import profile, ProfilerActivity
            core.execute(x)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                y = core.execute(x)
                torch.cuda.synchronize()
            symbols = sorted({e.name for e in prof.events() if str(e.device_type).endswith('.CUDA')
                              and ('gru_cell_' in e.name or 'reduce' in e.name)})
            assert all(any(key in s for s in symbols) for key in ('gru_cell_forward', 'gru_cell_backward'))
            assert y['workspace'].shape == (800, 320)
            assert all(t.is_cuda and t.dtype == torch.float32 for t in y.values())
            row.update(role='A100_ATen', kernels=symbols, outputs=core.pack(y),
                       device=torch.cuda.get_device_name(), torch=torch.__version__,
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                       tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32])
        else:
            prior = expected[f'{layer}:{step}']
            assert hashes == prior['inputs']
            arms = {'mspec07': lambda: mspec07_cell(x), 'mature': lambda: core.execute(x),
                    'aligned': lambda: core.execute(x, cell)}
            for name, call in arms.items():
                row[name] = core.pack(call())
                if name in prior:
                    assert {k:v['sha'] for k,v in row[name].items()} == prior[name], (layer, step, name)
            timing = {name:[] for name in arms}
            names = list(arms)
            for rep in range(7):
                for name in names[rep%3:]+names[:rep%3]:
                    torch.npu.synchronize()
                    start = perf_counter()
                    arms[name]()
                    torch.npu.synchronize()
                    if rep >= 2:
                        timing[name].append((perf_counter()-start)*1e6)
            row.update(role='950PR', synchronized_cell_us={k:median(v) for k,v in timing.items()},
                       cell_samples_us=timing)
        print('ALSTM_NATIVE_PAIR', json.dumps(row, separators=(',',':')), flush=True)
    raise core.Done


if __name__ == '__main__':
    assert core.A100 or os.environ.get('MODEL_DEVICE_QUEUE_OWNER') == 'ALSTM'
    core.run = run
    try:
        core.main()
    except core.Done:
        print('ALSTM_NATIVE_PAIR_DONE_NO_UPDATE', flush=True)
    else:
        raise RuntimeError('First batch boundary missing')
