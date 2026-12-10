"""Proposed observed two-update evidence. No device execution authorized by this file."""
import argparse
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

FIX=Path('/workspace/gru_alignment/fullcompat_queue_fix_20261201')
BASE=Path('/workspace/gru_alignment/fullcompat_effective_20261201_v1')
os.environ.setdefault('RNA_LIBRARY',str(FIX/'build/libop_l1_dw_rna_reg.so'))
os.environ.setdefault('RNA_EXPECTED_BINARY_SHA','ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e')
sys.path[:0]=[str(FIX),str(BASE)]
# This existing single-file dependency was deployed and passed P01-M; never copy/change it here.
import model_evidence_only as common
from candidate import FullCompatibility
import effective_vjp
h,torch,archived=common.h,common.torch,common.archived
SECOND_BATCH='d1e00e1d7ac400d361d65de4f9d743f3017360191274e466b5a1b35f1c9796ba'


def emit(tag,**values):
    print('P02_L_RESULT',tag,json.dumps(values,allow_nan=False,sort_keys=True),flush=True)


def preflight():
    assert os.environ['RNA_EXPECTED_BINARY_SHA']=='ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e'
    assert Path(os.environ['RNA_LIBRARY']).resolve()==(FIX/'build/libop_l1_dw_rna_reg.so').resolve()
    assert sys.version_info[:3]==(3,12,13) and torch.__version__.startswith('2.10.0')
    assert common.sys.modules['torch_npu'].__version__=='2.10.0.post4'
    common.preflight()
    expected={'candidate.py':'0d6f94f1ddc2cb3a260557f25137eb588aa7fd7c842a9eb38830a03b57123c7f',
              'effective_vjp.py':'14e928a220c575801620619d219f145b73c0fcf19cff0f4ce10d66b8a80a284e'}
    for name,sha in expected.items():assert h.sha((BASE/name).read_bytes())==sha
    assert h.sha((FIX/'model_evidence_only.py').read_bytes())=='6e46e711326f9cdc0c7ef98c074a6b9a0437cf37d16504f9ecdae3e26469a5bd'
    assert Path(common.__file__).resolve()==FIX/'model_evidence_only.py'
    h.load_frozen_model();common.load_official();archived.read_cell()
    assert not torch.npu.is_initialized()
    emit('preflight',actual_imports={m.__name__:m.__file__ for m in [common,effective_vjp,h,archived]},
         cpu_import=True,npu_initialized=False,target_runtime_precheck=True)


def main():
    assert os.environ['MODEL_DEVICE_QUEUE_OWNER']=='GRU'
    assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    preflight();compute=common.load_official()
    cls=h.load_frozen_model();cfg=h.YAML(typ='safe').load(h.CONFIG)
    h.qlib.init(**cfg['qlib_init']);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    model=h.init_instance_by_config(cfg['task']['model']);data=h.init_instance_by_config(cfg['task']['dataset'])
    assert type(model) is cls and model.seed==20261123 and model.batch_size==800
    assert h.initial(model.GRU_model)==h.INITIAL and not model.train_optimizer.state
    candidate=FullCompatibility(h.mixed_fused_layer,archived.read_cell(),compute)
    params=dict(model.GRU_model.named_parameters());assert len(params)==10
    original_epoch=cls.train_epoch;updates=0
    def audit(loader):
        nonlocal updates
        for number,batch in enumerate(islice(loader,2),1):
            assert updates<2
            features=h.digest(batch[0][:,:,:-1].float().contiguous())
            assert features==(h.FIRST_BATCH if number==1 else SECOND_BATCH)
            trace=common.Trace();raw={};clip={};raw_storage={};clip_storage={};losses=[];predictions=[]
            before={n:h.digest(p) for n,p in params.items()};rng=h.rng()
            def raw_hook(name,g):
                raw_storage[name]=common.storage(g);raw[name]=g.detach().clone()
                # None means unchanged original gradient; snapshot is never returned.
            def pre_adam(*_):
                for n,p in params.items():
                    clip_storage[n]=common.storage(p.grad);clip[n]=p.grad.detach().clone()
            handles=[p.register_hook(lambda g,n=n:raw_hook(n,g)) for n,p in params.items()]
            handles.append(model.train_optimizer.register_step_pre_hook(pre_adam))
            handles.append(model.GRU_model.register_forward_hook(lambda m,a,out:predictions.append(out.detach())))
            loss_fn=model.loss_fn
            def loss(*a,**kw):
                out=loss_fn(*a,**kw);losses.append(out.detach());return out
            candidate.dw_calls.clear();started=time.monotonic()
            try:
                with patch.object(h.npu_rnn,'gru_layer_forward',candidate),patch.object(effective_vjp._WeightVJP,'backward',staticmethod(trace.backward)),patch.object(model,'loss_fn',loss):
                    original_epoch(model,[batch])
                updates+=1
                assert len(candidate.dw_calls)==2 and len(trace.records)==2
                assert sorted(r['role'] for r in trace.records)==['input','recurrent']
                # Same logical post-step clear as qrun; retained trace still observes lifetimes.
                candidate.dw_calls.clear()
            finally:
                for handle in handles:handle.remove()
            assert len(losses)==len(predictions)==1 and set(raw)==set(clip)==set(params)
            assert h.same_rng(rng,h.rng())
            paired_matches=[]
            for r in trace.records:
                role=r['role'];name='rnn.weight_'+('ih' if role=='input' else 'hh')+'_l1'
                assert tuple(r['source'].shape)==(16000,64) and tuple(r['gate'].shape)==(16000,192)
                assert tuple(r['value'].shape)==(192,64)
                ref=common.l1_dw(r['source'],r['gate'],convert=True)
                paired_matches.append(torch.equal(ref,r['value']) and torch.equal(r['value'],raw[name]))
                cpu_values={k:v.detach().cpu().double() for k,v in {'returned':r['value'],'raw':raw[name],'reference':ref}.items()}
                original_value_rms={k:float(v.square().mean().sqrt()) for k,v in cpu_values.items()}
                emit('paired_real_dw',step=number,role=role,source_sha=h.digest(r['source']),gate_sha=h.digest(r['gate']),
                     source_storage=common.storage(r['source']),gate_storage=common.storage(r['gate']),
                     returned_storage=common.storage(r['value']),raw_storage=raw_storage[name],adam_storage=clip_storage[name],
                     returned_sha=h.digest(r['value']),reference_sha=h.digest(ref),raw_sha=h.digest(raw[name]),
                     error=archived.stats(cpu_values['reference'],cpu_values['returned']),
                     original_value_rms_cpu_double=original_value_rms,
                     observation='retained real operands/outputs; post-step reference and CPU-double RMS statistics/readbacks; not unobserved path',a100_same_operand_error='UNKNOWN')
            # Preserve both routes' failure evidence before stopping any next update.
            assert len(paired_matches)==2 and all(paired_matches),'RNA/returned/raw mismatch; both route diagnostics emitted'
            state={}
            for name,p in params.items():
                st=model.train_optimizer.state[p];assert st['step'].item()==number
                assert torch.equal(clip[name],raw[name].clamp(-3,3))
                values={'raw':raw[name],'clip':clip[name],'m':st['exp_avg'],'v':st['exp_avg_sq'],'param':p.detach()}
                assert all(bool(v.isfinite().all()) for v in values.values())
                state[name]={'before_param_sha':before[name],**{k+'_sha':h.digest(v) for k,v in values.items()},'adam_step':number}
            emit('update',step=number,features=features,loss=float(losses[0]),prediction_first4=predictions[0].flatten()[:4].detach().cpu().tolist(),
                 state=state,rng_unchanged=True,clip_verified=True,sole_rna_edges=2,
                 elapsed_with_reference_readbacks=time.monotonic()-started,
                 snapshots='existing candidate dw clone plus raw/Adam-input audit clones, none returned',
                 sync='no explicit global sync; CPU digest/equality/readbacks observe execution; differs from h.step timing sync')
            # Drop observations before advancing next batch; original p.grad stays framework-owned.
            trace.records.clear();raw.clear();clip.clear()
        assert updates==2
        emit('complete',updates=updates,full_qruns=0,original_unobserved_replay=False,
             archive_bridge='only compare emitted hashes offline under disclosed lifecycle and observation differences')
        raise h.TwoStepsComplete
    model.train_epoch=audit
    try:model.fit(data)
    except h.TwoStepsComplete:return
    raise RuntimeError('planned two-update stop missing')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.preflight:preflight()
    else:main()
