"""One full candidate, two real updates. No isolated RNA/TTK repeats."""
import sys
sys.path.extend(['/workspace/gru_alignment/fullcompat_effective_20261201_v1','/workspace/gru_alignment/l1_dw_rna.niVjV4','/workspace/gru_alignment/fullcompat_vjp_evidence_20261201'])
import inspect
from itertools import islice
import json
import os
from pathlib import Path
from unittest.mock import patch
import torch
import real_steps as h
import real_sequence as archived
from candidate import FullCompatibility
from npu_l1_dw_check import sequence, compact, references


def emit(tag, **data):
    print('RESULT',tag,json.dumps(data,allow_nan=False,sort_keys=True),flush=True)


def main():
    assert os.environ['MODEL_DEVICE_QUEUE_OWNER']=='GRU'
    assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    # Load exact FIFO125 product, without repeating its independent pack tests.
    import importlib.util
    path=Path(__file__).with_name('wrapper.py').resolve()
    spec=importlib.util.spec_from_file_location('official_rna_wrapper',path)
    op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
    binary=op.load_library(os.environ['GRU_L1_RNA_LIBRARY'])
    assert h.sha(binary.read_bytes())==os.environ['RNA_EXPECTED_BINARY_SHA']
    assert h.sha(h.CONFIG.read_bytes())=='26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
    assert h.sha(Path(inspect.getfile(h.npu_rnn.gru_layer_forward)).read_bytes())=='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    cls=h.load_frozen_model();cfg=h.YAML(typ='safe').load(h.CONFIG)
    h.qlib.init(**cfg['qlib_init']);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    m=h.init_instance_by_config(cfg['task']['model']);data=h.init_instance_by_config(cfg['task']['dataset'])
    assert type(m) is cls and m.seed==20261123 and m.batch_size==800
    assert h.initial(m.GRU_model)==h.INITIAL and not m.train_optimizer.state
    cell=archived.read_cell(); candidate=FullCompatibility(h.mixed_fused_layer,cell,op.l1_dw)
    witness=references('a100_points.json');epoch=cls.train_epoch
    baseline=json.loads(Path('baseline_two_steps.json').read_text())
    def audit(loader):
        for number,batch in enumerate(islice(loader,2),1):
            batch_sha=h.digest(batch[0][:,:,:-1].float().contiguous())
            assert batch_sha==(h.FIRST_BATCH if number==1 else 'd1e00e1d7ac400d361d65de4f9d743f3017360191274e466b5a1b35f1c9796ba')
            if number==1:
                start=h.rng()
                vjp=sequence(m,batch,candidate,witness)
                assert not torch.equal(vjp['d.weight_ih_l1'],vjp['d.weight_hh_l1']), 'original VJP duplicate persists'
                assert h.same_rng(start,h.rng())
                for name,value in vjp.items():
                    emit('native_sample',name=name,**compact(value,witness['tensors'].get(name)),
                         same_internal_operands=False)
            candidate.dw_calls.clear()
            losses=[];loss_fn=m.loss_fn
            def loss(*a,**kw):
                value=loss_fn(*a,**kw);losses.append(value.detach());return value
            start_rng=h.rng()
            with patch.object(h,'mixed_fused_layer',candidate),patch.object(m,'loss_fn',loss):
                values,seconds,adam=h.step(m,batch,0,epoch)
            assert len(losses)==1 and len(candidate.dw_calls)==2
            # Two independent dW edges must reach raw grads exactly, before clipping.
            for name in ['rnn.weight_ih_l1','rnn.weight_hh_l1']:
                assert sum(torch.equal(values['raw/'+name],v) for v in candidate.dw_calls)==1
            assert not torch.equal(values['raw/rnn.weight_ih_l1'],values['raw/rnn.weight_hh_l1'])
            assert len(adam)==10 and set(adam.values())=={number}
            for name in adam:
                assert torch.equal(values['clip/'+name],values['raw/'+name].clamp(-3,3))
            assert h.same_rng(start_rng,h.rng())
            old=baseline[str(number)]
            hashes={name:h.digest(v) for name,v in values.items()}
            matches={name:hashes[name]==old['hashes'].get(name) for name in values}
            summary={name:dict(mean=float(v.double().mean()),rms=float(v.double().square().mean().sqrt()),
                              min=float(v.min()),max=float(v.max())) for name,v in values.items()}
            emit('effective_update',step=number,loss=float(losses[0]),baseline_loss=old['loss'],
                 seconds=seconds,features=batch_sha,adam=adam,rng_unchanged=True,
                 exclusive_rna_edges=2,clip_verified=True,baseline_hash_matches=matches,summary=summary,
                 prediction_first4=values['y'].flatten()[:4].detach().cpu().tolist(),
                 baseline_full_tensor_error="UNKNOWN: historical archive has hashes only",
                 hashes={name:h.digest(v) for name,v in values.items()},
                 native_same_operand_dw_error='UNKNOWN')
        assert number==2
        emit('complete',candidate_updates=2,baseline_updates=0,full_qruns=0)
        raise h.TwoStepsComplete
    m.train_epoch=audit
    try:m.fit(data)
    except h.TwoStepsComplete:return
    raise RuntimeError('Missing planned stop')


if __name__=='__main__':main()
