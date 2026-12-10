"""Two GSPEC-16 updates with observation-only L1 dW diagnostics."""
import inspect
from itertools import islice
import json
import os
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
import real_steps as h
from paired_dw_probe import RNA, compare


def emit(tag, **fields):
    print('RESULT', tag, json.dumps(fields, allow_nan=False, sort_keys=True), flush=True)


def main():
    assert os.environ['MODEL_DEVICE_QUEUE_OWNER'] == 'GRU'
    assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    from npu_l1_dw_check import use_cannbot
    official_compute = use_cannbot(torch.device('npu:0'))
    frozen = h.load_frozen_model()
    assert h.sha(h.CONFIG.read_bytes()) == '26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
    assert h.sha(Path(inspect.getfile(h.npu_rnn.gru_layer_forward)).read_bytes()) == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    cfg = h.YAML(typ='safe').load(h.CONFIG)
    h.qlib.init(**cfg['qlib_init'])
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    model = h.init_instance_by_config(cfg['task']['model'])
    dataset = h.init_instance_by_config(cfg['task']['dataset'])
    assert type(model) is frozen and model.seed == 20261123 and model.batch_size == 800
    assert h.initial(model.GRU_model) == h.INITIAL and not model.train_optimizer.state
    train = type(model).train_epoch
    original = F.linear
    def audit(loader):
        for number, batch in enumerate(islice(loader, 2), 1):
            expected = h.FIRST_BATCH if number == 1 else 'd1e00e1d7ac400d361d65de4f9d743f3017360191274e466b5a1b35f1c9796ba'
            assert h.digest(batch[0][:,:,:-1].float().contiguous()) == expected
            rnn = model.GRU_model.rnn
            captured = []
            loss_values = []
            loss_fn = model.loss_fn
            def loss_watch(*args, **kwargs):
                value = loss_fn(*args, **kwargs)
                loss_values.append(value.detach())
                return value
            def watched(a, w, *args, **kwargs):
                y = original(a, w, *args, **kwargs)
                if w is rnn.weight_ih_l1 or w is rnn.weight_hh_l1:
                    record = {'kind': 'input' if w is rnn.weight_ih_l1 else 'recurrent',
                              'source': a.detach().clone(), 'stride': list(a.stride())}
                    def save(g):
                        record['g'] = g.detach().clone()
                    y.register_hook(save)
                    captured.append(record)
                return y
            with patch.object(F, 'linear', watched), patch.object(model, 'loss_fn', loss_watch):
                tensors, seconds, adam = h.step(model, batch, 0, train)
            assert len(adam) == 10 and set(adam.values()) == {number}
            assert len(loss_values) == 1
            rng_before = h.rng()
            records = {}
            for kind in ('input', 'recurrent'):
                rows = [c for c in captured if c['kind'] == kind]
                assert len(rows) == (1 if kind == 'input' else 20)
                if kind == 'input':
                    a = rows[0]['source'].transpose(0,1).reshape(16000,64)
                    g = rows[0]['g'].transpose(0,1).reshape(16000,192)
                else:
                    a = torch.cat([c['source'] for c in rows],0)
                    g = torch.cat([c['g'] for c in rows],0)
                assert bool(a.isfinite().all()) and bool(g.isfinite().all())
                # Both diagnostics use identical real operands and ordinary FP32 GEMM.
                vals, timings = {}, {}
                for conversion in (False, True):
                    torch.npu.synchronize()
                    start = h.time.perf_counter()
                    vals[conversion] = RNA.l1_dw(a, g, convert=conversion)
                    torch.npu.synchronize()
                    timings[str(conversion)] = h.time.perf_counter()-start
                official = official_compute(a, g)
                assert torch.equal(official.view(torch.int32), vals[True].view(torch.int32))
                raw = tensors['raw/rnn.weight_'+('ih' if kind == 'input' else 'hh')+'_l1']
                records[kind] = {'source_sha':h.digest(a),'upstream_sha':h.digest(g),
                    'source_shape':list(a.shape),'upstream_shape':list(g.shape),
                    'original_source_strides':[c['stride'] for c in rows],
                    'packed_source_stride':list(a.stride()),'packed_upstream_stride':list(g.stride()),
                    'official_vs_mature_rna':compare(vals[True], official),
                    'rna_vs_fp32':compare(vals[False],vals[True]),
                    'fp32_vs_effective_baseline':compare(raw,vals[False]),
                    'rna_vs_effective_baseline':compare(raw,vals[True]),
                    'cold_seconds':timings,'native_full_gemm_error':'UNKNOWN',
                    'provenance':'GSPEC-16 explicit projection autograd; not fused cuDNN internal operands',
                    'fp32_sha':h.digest(vals[False]),'rna_sha':h.digest(vals[True])}
            assert h.same_rng(rng_before,h.rng())
            params = dict(model.GRU_model.named_parameters())
            assert all(torch.equal(tensors['clip/'+n],tensors['raw/'+n].clamp(-3,3)) for n in params)
            emit('real_step', number=number,features=expected,loss=loss_values[0].item(),
                 instrumented_step_seconds=seconds,adam_steps=adam,diagnostics_rng_unchanged=True,
                 clip_value_3_verified=True,paired_dw=records,
                 hashes={k:h.digest(v) for k,v in tensors.items()})
        assert number == 2
        emit('complete', parameter_updates=2,full_qruns=0)
        raise h.TwoStepsComplete
    model.train_epoch = audit
    try:
        model.fit(dataset)
    except h.TwoStepsComplete:
        return
    raise RuntimeError('Missing two-step stop')


if __name__ == '__main__':
    main()
