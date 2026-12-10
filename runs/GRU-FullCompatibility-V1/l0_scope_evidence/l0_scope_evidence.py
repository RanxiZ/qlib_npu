"""Proposed two-arm L0 gate scope evidence. No Adam update, no A100 accuracy claim."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

BASE=Path('/workspace/gru_alignment/fullcompat_effective_20261201_v1')
FIX=Path('/workspace/gru_alignment/fullcompat_queue_fix_20261201')
LIB_SHA='ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e'
os.environ.setdefault('RNA_LIBRARY',str(FIX/'build/libop_l1_dw_rna_reg.so'))
os.environ.setdefault('RNA_EXPECTED_BINARY_SHA',LIB_SHA)
os.chdir(BASE)
sys.path[:0]=[str(FIX),str(BASE)]
import model_evidence_only as common
from candidate import FullCompatibility
import effective_vjp
h,torch,archived=common.h,common.torch,common.archived


def emit(tag,**data):
    print('L0_SCOPE_RESULT',tag,json.dumps(data,allow_nan=False,sort_keys=True),flush=True)


def preflight():
    assert Path(os.environ['RNA_LIBRARY']).resolve()==FIX/'build/libop_l1_dw_rna_reg.so'
    assert os.environ['RNA_EXPECTED_BINARY_SHA']==LIB_SHA
    assert sys.version_info[:3]==(3,12,13)
    import torch_npu
    assert torch.__version__.startswith('2.10.0') and torch_npu.__version__=='2.10.0.post4'
    for p,expected in [(FIX/'model_evidence_only.py','6e46e711326f9cdc0c7ef98c074a6b9a0437cf37d16504f9ecdae3e26469a5bd'),
                       (BASE/'candidate.py','0d6f94f1ddc2cb3a260557f25137eb588aa7fd7c842a9eb38830a03b57123c7f'),
                       (BASE/'effective_vjp.py','14e928a220c575801620619d219f145b73c0fcf19cff0f4ce10d66b8a80a284e')]:
        assert h.sha(p.read_bytes())==expected,str(p)
    common.preflight();h.load_frozen_model();compute=common.load_official();cell=archived.read_cell()
    # Exercise actual installed configuration without writing any precision setter.
    assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    assert Path(common.__file__).resolve()==FIX/'model_evidence_only.py'
    assert not torch.npu.is_initialized()
    emit('preflight',actual_imports={m.__name__:m.__file__ for m in [common,effective_vjp,h,archived]},
         library_sha=LIB_SHA,cube_policy='assert-only unchanged None',npu_initialized=False)
    return compute,cell


def cpu(x):
    value=x.detach().cpu().contiguous()
    assert bool(value.isfinite().all())
    return value


def summary(x):
    z=x.double()
    return dict(sha=h.sha(x.contiguous().numpy().tobytes()),shape=list(x.shape),
                rms=float(z.square().mean().sqrt()),mean=float(z.mean()),min=float(z.min()),max=float(z.max()))


def main():
    assert os.environ['MODEL_DEVICE_QUEUE_OWNER']=='GRU'
    compute,cell=preflight()
    cls=h.load_frozen_model();cfg=h.YAML(typ='safe').load(h.CONFIG)
    h.qlib.init(**cfg['qlib_init']);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    outer=h.init_instance_by_config(cfg['task']['model']);data=h.init_instance_by_config(cfg['task']['dataset'])
    assert type(outer) is cls and outer.seed==20261123 and outer.batch_size==800
    assert h.initial(outer.GRU_model)==h.INITIAL and not outer.train_optimizer.state
    epoch=cls.train_epoch
    class BeforeAdam(Exception):pass
    def audit(loader):
        batch=next(iter(loader));features=h.digest(batch[0][:,:,:-1].float().contiguous());assert features==h.FIRST_BATCH
        rng=h.rng();results={}
        for arm_name in ['A_fullcompat','B_only_L0_mature_gate']:
            arm=object.__new__(cls);vars(arm).update(vars(outer));arm.GRU_model=copy.deepcopy(outer.GRU_model)
            arm.train_optimizer=torch.optim.Adam(arm.GRU_model.parameters(),**outer.train_optimizer.defaults)
            assert h.initial(arm.GRU_model)==h.INITIAL and not arm.train_optimizer.state
            h.set_rng(rng);candidate=FullCompatibility(h.mixed_fused_layer,cell,compute)
            trace=common.Trace();raw={};clipped={};sequences=[];prediction=[];losses=[];roles=[]
            params=dict(arm.GRU_model.named_parameters());assert len(params)==10
            before={n:h.digest(p) for n,p in params.items()}
            def raw_hook(name,g):raw[name]=g.detach().clone()
            handles=[p.register_hook(lambda g,n=n:raw_hook(n,g)) for n,p in params.items()]
            def stop(*_):
                for n,p in params.items():clipped[n]=p.grad.detach().clone()
                raise BeforeAdam
            handles.append(arm.train_optimizer.register_step_pre_hook(stop))
            handles.append(arm.GRU_model.register_forward_hook(lambda m,a,y:prediction.append(y.detach().clone())))
            def layer(x,wi,wh,bi,bh):
                is_l0=wi.shape[1]==20;roles.append('L0' if is_l0 else 'L1')
                # Both paths use the exact same baseline projections/bias. Only A's
                # original FullCompatibility L0 cell substitution is omitted in B.
                out=(candidate.baseline(x,wi,wh,bi,bh) if is_l0 and arm_name=='B_only_L0_mature_gate'
                     else candidate(x,wi,wh,bi,bh))
                sequences.append(out.detach().clone());return out
            original_loss=arm.loss_fn
            def loss(*a,**kw):
                out=original_loss(*a,**kw);losses.append(out.detach().clone());return out
            stopped=False;started=time.monotonic()
            try:
                with patch.object(h.npu_rnn,'gru_layer_forward',layer),patch.object(effective_vjp._WeightVJP,'backward',staticmethod(trace.backward)),patch.object(arm,'loss_fn',loss):
                    try:epoch(arm,[batch])
                    except BeforeAdam:stopped=True
            finally:
                for handle in handles:handle.remove()
            assert stopped and not arm.train_optimizer.state
            assert before=={n:h.digest(p) for n,p in params.items()} and h.initial(arm.GRU_model)==h.INITIAL
            assert h.same_rng(rng,h.rng()) and roles==['L0','L1']
            assert len(losses)==len(prediction)==1 and len(sequences)==len(candidate.dw_calls)==len(trace.records)==2
            assert sorted(r['role'] for r in trace.records)==['input','recurrent']
            assert set(raw)==set(clipped)==set(params)
            tensors={'sequence/L0':cpu(sequences[0]),'sequence/L1':cpu(sequences[1]),'prediction':cpu(prediction[0]),'loss':cpu(losses[0])}
            assert all(tuple(x.shape)==(800,20,64) for x in sequences)
            for n in params:
                assert torch.equal(clipped[n],raw[n].clamp(-3,3))
                tensors['raw/'+n]=cpu(raw[n]);tensors['clip/'+n]=cpu(clipped[n])
            for rec in trace.records:
                role=rec['role'];n='rnn.weight_'+('ih' if role=='input' else 'hh')+'_l1'
                assert torch.equal(rec['value'],raw[n]),'sole RNA raw-slot mapping failed'
                tensors['L1source/'+role]=cpu(rec['source']);tensors['L1adjoint/'+role]=cpu(rec['gate'])
            results[arm_name]=tensors
            emit('arm',arm=arm_name,loss=float(tensors['loss']),parameter_updates=0,optimizer_state_empty=True,
                 parameters_unchanged=True,initial_state=h.INITIAL,features=features,rng_restored_and_unchanged=True,
                 layers=roles,sole_rna_edges=2,clip_verified=True,summary={n:summary(v) for n,v in tensors.items()},
                 observed_seconds=time.monotonic()-started,
                 observation='retained L1 source/adjoint, raw/clip/sequence snapshots, CPU readback; no h.step global timing sync')
            candidate.dw_calls.clear();trace.records.clear()
        a,b=results.values();assert set(a)==set(b)
        deltas={}
        for n in a:
            assert a[n].shape==b[n].shape
            diff=b[n].double()-a[n].double()
            deltas[n]=dict(rms=float(diff.square().mean().sqrt()),mae=float(diff.abs().mean()),
                           max_abs=float(diff.abs().max()),unequal=int(torch.count_nonzero(diff)),elements=diff.numel())
        emit('comparison',direction='B minus A',complete_tensor_errors=deltas,a100_actual_error='UNKNOWN',
             interpretation='sensitivity/control evidence only; lower Loss is not alignment gain')
        assert not outer.train_optimizer.state and h.initial(outer.GRU_model)==h.INITIAL
        h.set_rng(rng)
        emit('complete',parameter_updates=0,arms=2,full_qruns=0,fixed_u_runs=0,
             changed_factor='L0 NativeAct cell substitution only; baseline projections and L1 combination retained')
        raise h.TwoStepsComplete
    outer.train_epoch=audit
    try:outer.fit(data)
    except h.TwoStepsComplete:return
    raise RuntimeError('planned zero-update stop missing')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');args=p.parse_args()
    if args.preflight:preflight()
    else:main()
