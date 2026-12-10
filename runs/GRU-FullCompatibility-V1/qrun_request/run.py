"""P04-Q1 research entry. Prepared locally; deployment/execution require approval."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType, SimpleNamespace

BASE = Path('/workspace/gru_alignment/fullcompat_effective_20261201_v1')
FIX = Path('/workspace/gru_alignment/fullcompat_queue_fix_20261201')
RUN = Path('/workspace/gru_alignment/fullcompat_v1_qrun_20261202')
CONFIG = Path('/workspace/gru_alignment/GRU-N01_qf3bn2t1/npu.yaml')
LIBRARY_SHA = 'ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e'
IDENTITIES = {
    CONFIG: '26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5',
    FIX / 'build/libop_l1_dw_rna_reg.so': LIBRARY_SHA,
    FIX / 'l1_dw_rna_reg.asc': 'c246571ade451f1b7b38d734aa9e0941a0acd6a719c44d210ba9ebbbbe59f2f0',
    BASE / 'candidate.py': '0d6f94f1ddc2cb3a260557f25137eb588aa7fd7c842a9eb38830a03b57123c7f',
    BASE / 'effective_vjp.py': '14e928a220c575801620619d219f145b73c0fcf19cff0f4ce10d66b8a80a284e',
}


def emit(tag, **values):
    print('P04_RESULT', tag, json.dumps(values, allow_nan=False, sort_keys=True), flush=True)


def load():
    for path, expected in IDENTITIES.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, str(path)
    # Existing harness has documented relative native_bias/frozen_qlib paths.
    os.chdir(BASE)
    sys.path[:0] = [str(FIX), str(BASE), '/workspace/gru_alignment/l1_dw_rna.niVjV4']
    import torch
    import torch_npu
    import real_steps as h
    import real_sequence as archived
    import candidate
    import effective_vjp
    import wrapper
    from qlib.cli.run import run
    cfg = h.YAML(typ='safe').load(CONFIG)
    assert 'exp_manager' not in cfg.get('qlib_init', {}), 'Require isolated recorder URI from fresh cwd'
    cls = h.load_frozen_model()
    assert h.sha(Path(inspect.getfile(h.npu_rnn.gru_layer_forward)).read_bytes()) == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    assert Path(inspect.getfile(candidate)).resolve() == (BASE / 'candidate.py').resolve()
    assert Path(inspect.getfile(effective_vjp)).resolve() == (BASE / 'effective_vjp.py').resolve()
    assert Path(inspect.getfile(wrapper)).resolve() == (FIX / 'wrapper.py').resolve()
    assert sys.version_info[:3] == (3, 12, 13)
    assert torch.__version__.startswith('2.10.0') and torch_npu.__version__ == '2.10.0.post4'
    wrapper.load_library(FIX / 'build/libop_l1_dw_rna_reg.so')
    cell = archived.read_cell()
    assert not torch.npu.is_initialized()
    emit('preflight', npu_initialized=False, library_sha256=LIBRARY_SHA,
         imported_paths={m.__name__: inspect.getfile(m) for m in [h, archived, candidate, effective_vjp, wrapper]})
    return torch, h, candidate.FullCompatibility, wrapper.l1_dw, cell, cls, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    torch, h, FullCompatibility, compute, cell, cls, run = load()
    if args.preflight:
        return
    assert os.environ['MODEL_DEVICE_QUEUE_OWNER'] == 'GRU'
    assert Path(__file__).resolve().parent == RUN
    assert RUN.is_dir() and not (RUN / 'mlruns').exists(), 'Require fresh isolated recorder directory'
    assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    candidate = FullCompatibility(h.mixed_fused_layer, cell, compute)
    native = h.npu_rnn.gru_layer_forward
    phase = None
    train_batches = 0
    eval_rows = []

    def projection(x, weight, bias):
        torch.npu.matmul.allow_hf32 = weight.shape[1] == 64
        return torch.nn.functional.linear(x, weight, bias)

    mixed = FunctionType(native.__code__, dict(native.__globals__, F=SimpleNamespace(linear=projection)))

    def layer(*values, **kwargs):
        assert not torch.npu.matmul.allow_hf32
        assert values[0].is_npu and values[0].dtype == torch.float32
        try:
            return (candidate if phase == 'train' else mixed)(*values, **kwargs)
        finally:
            torch.npu.matmul.allow_hf32 = False

    train_epoch = cls.train_epoch
    test_epoch = cls.test_epoch
    predict = cls.predict

    def train(model, loader):
        nonlocal phase, train_batches
        previous, phase = phase, 'train'
        if train_batches == 0:
            assert model.seed == 20261123 and model.batch_size == 800
            assert h.initial(model.GRU_model) == h.INITIAL and not model.train_optimizer.state
            assert type(model.train_optimizer) is torch.optim.Adam

        def batches():
            nonlocal train_batches
            for batch in loader:
                candidate.dw_calls.clear()
                if train_batches == 0:
                    assert h.digest(batch[0][:, :, :-1].float().contiguous()) == h.FIRST_BATCH
                yield batch
                assert len(candidate.dw_calls) == 2, 'Require sole paired L1 RNA edges per update'
                train_batches += 1
                candidate.dw_calls.clear()
        try:
            return train_epoch(model, batches())
        finally:
            candidate.dw_calls.clear()
            phase = previous

    def evaluate(model, loader):
        nonlocal phase
        tag = 'train_eval' if len(eval_rows) % 2 == 0 else 'valid'
        previous, phase = phase, tag
        try:
            result = test_epoch(model, loader)
            row = dict(epoch=len(eval_rows) // 2, phase=tag, loss=str(result[0]), score=str(result[1]))
            eval_rows.append(row)
            emit('epoch_raw', **row)
            return result
        finally:
            phase = previous

    def prediction(*values, **kwargs):
        nonlocal phase
        previous, phase = phase, 'predict'
        try:
            return predict(*values, **kwargs)
        finally:
            phase = previous

    h.npu_rnn.gru_layer_forward = layer
    cls.train_epoch, cls.test_epoch, cls.predict = train, evaluate, prediction
    os.chdir(RUN)
    try:
        sys.argv = ['qrun', str(CONFIG)]
        run()
        valid = [x for x in eval_rows if x['phase'] == 'valid']
        best = max(range(len(valid)), key=lambda i: float(valid[i]['score']))
        emit('complete', seconds=time.monotonic() - started, natural_epochs=len(valid),
             best_epoch_zero_based=best, updates=train_batches, training='FullCompatibility-V1',
             train_eval_valid_predict='GSPEC-16 original D MixedProjection',
             library_sha256=LIBRARY_SHA, audit_dw_snapshots='existing candidate snapshots; cleared per batch')
    finally:
        h.npu_rnn.gru_layer_forward = native
        cls.train_epoch, cls.test_epoch, cls.predict = train_epoch, test_epoch, predict


if __name__ == '__main__':
    main()
