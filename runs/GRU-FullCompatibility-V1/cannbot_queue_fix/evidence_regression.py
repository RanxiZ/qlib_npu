"""Single bounded forensic task; original vs retained-reference observation, zero updates."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

BASE=Path('/workspace/gru_alignment/fullcompat_effective_20261201_v1')
OLD=Path('/workspace/gru_alignment/l1_dw_rna.niVjV4')
BINARY=Path(os.environ.get('RNA_LIBRARY',str(OLD/'cannbot_reg/build/libop_l1_dw_rna_reg.so')))
sys.path.extend([str(BASE),str(OLD),'/workspace/gru_alignment/fullcompat_vjp_evidence_20261201'])
import torch
import real_steps as h
import real_sequence as archived
from npu_l1_dw_check import sequence, compact, references
import effective_vjp
from candidate import FullCompatibility
from l1_dw_rna import l1_dw
from pair_probe import probe, storage, sha


def emit(tag,**fields):
    print('RESULT',tag,json.dumps(fields,allow_nan=False,sort_keys=True),flush=True)


def load_official():
    spec=importlib.util.spec_from_file_location('frozen_rna_wrapper',Path(__file__).with_name('wrapper.py'))
    op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
    assert h.sha(BINARY.read_bytes())==os.environ['RNA_EXPECTED_BINARY_SHA']
    op.load_library(BINARY)
    return op.l1_dw


class Trace:
    def __init__(self):self.records=[]
    def backward(self,ctx,*gradients):
        # Same source ordering and same compute callable as the frozen implementation.
        source=(effective_vjp.time_major(ctx.sources[0]) if ctx.whole_sequence else torch.cat(ctx.sources))
        gate=(effective_vjp.time_major(gradients[0]) if ctx.whole_sequence else torch.cat(gradients))
        value=ctx.compute(source,gate)
        self.records.append(dict(role='input' if ctx.whole_sequence else 'recurrent',
            source=source,gate=gate,value=value,meta=dict(source=storage(source),gate=storage(gate),
            output=storage(value),stream=int(torch.npu.current_stream().npu_stream))))
        # Return the original object: no clone, no replacement, no host read here.
        return value,None,None,None,None,None
    def report(self,stage,collected):
        assert len(self.records)==2
        for order,r in enumerate(self.records):
            role=r['role']; name='rnn.weight_'+('ih' if role=='input' else 'hh')+'_l1'
            got=collected[name]
            # All reference computations and CPU observations occur after the graph completes.
            ref=l1_dw(r['source'],r['gate'],convert=True)
            emit('boundary',stage=stage,observation='retained_references_no_extra_sync',order=order,
                role=role,at_return=r['meta'],collected=storage(got),
                source_sha=sha(r['source']),gate_sha=sha(r['gate']),returned_sha=sha(r['value']),
                collected_sha=sha(got),reference_sha=sha(ref),
                returned_error=archived.stats(ref.detach().cpu(),r['value'].detach().cpu()),
                collected_error=archived.stats(ref.detach().cpu(),got.detach().cpu()))
            assert torch.equal(ref,r['value']) and torch.equal(ref,got), 'returned/collected mismatch against paired mature RNA'


def preflight():
    # Imported production graph and all dependencies; never constructs the NPU model.
    assert h.sha(h.CONFIG.read_bytes())=='26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
    assert h.sha(Path(inspect.getfile(h.npu_rnn.gru_layer_forward)).read_bytes())=='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
    assert h.sha(BINARY.read_bytes())==os.environ['RNA_EXPECTED_BINARY_SHA']
    assert not torch.npu.is_initialized()
    emit('preflight',dependencies=True,frozen_identities=True,npu_initialized=False)


def main():
    assert os.environ['MODEL_DEVICE_QUEUE_OWNER']=='GRU'
    assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    preflight();compute=load_official()
    emit('direct_orders',observation='retain_outputs_read_after_order',cases=probe(compute,lambda s,g:l1_dw(s,g,convert=True),'npu:0'))
    emit('direct_orders',observation='controlled_cpu_read_after_each_call',cases=probe(compute,lambda s,g:l1_dw(s,g,convert=True),'npu:0',read_each=True))
    cls=h.load_frozen_model();cfg=h.YAML(typ='safe').load(h.CONFIG)
    h.qlib.init(**cfg['qlib_init']);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    m=h.init_instance_by_config(cfg['task']['model']);data=h.init_instance_by_config(cfg['task']['dataset'])
    assert h.initial(m.GRU_model)==h.INITIAL and not m.train_optimizer.state
    candidate=FullCompatibility(h.mixed_fused_layer,archived.read_cell(),compute)
    witness=references(str(OLD/'a100_points.json'))
    original_backward=effective_vjp._WeightVJP.backward
    def audit(loader):
        batch=next(iter(loader));assert h.digest(batch[0][:,:,:-1].float().contiguous())==h.FIRST_BATCH
        initial_rng=h.rng()
        # Original FIFO126 path first; no new observer during either dW call.
        raw=sequence(m,batch,candidate,witness)
        assert not torch.equal(raw['d.weight_ih_l1'],raw['d.weight_hh_l1']), 'original unobserved duplicate persists'
        for name in ['d.weight_ih_l1','d.weight_hh_l1']:
            value=raw[name]
            emit('original_u',name=name,observation='original_fifo126_path',storage=storage(value),
                 **compact(value,witness['tensors'][name]))
        h.set_rng(initial_rng);trace=Trace()
        with patch.object(effective_vjp._WeightVJP,'backward',staticmethod(trace.backward)):
            traced=sequence(m,batch,candidate,witness)
        trace.report('fixed_u',{'rnn.weight_ih_l1':traced['d.weight_ih_l1'],'rnn.weight_hh_l1':traced['d.weight_hh_l1']})
        # Real train_epoch and original value-clipping; intercept exactly before Adam consumes .grad.
        h.set_rng(initial_rng);trace=Trace();captured={}
        params=dict(m.GRU_model.named_parameters()); raw_slots={}
        def save_raw(name,g):
            raw_slots[name]=storage(g)
            captured[name]=g.detach().clone()  # archival snapshot only; never returned to autograd
        handles=[p.register_hook(lambda g,n=n:save_raw(n,g)) for n,p in params.items()]
        class BeforeAdam(Exception):pass
        def before_adam(*_):
            trace.report('real_loss',{n:captured[n] for n in ['rnn.weight_ih_l1','rnn.weight_hh_l1']})
            for name,p in params.items():
                emit('adam_input',name=name,raw_storage=raw_slots[name],snapshot_storage=storage(captured[name]),adam_storage=storage(p.grad),
                     raw_sha=sha(captured[name]),adam_sha=sha(p.grad),
                     clip_verified=torch.equal(p.grad,captured[name].clamp(-3,3)))
            raise BeforeAdam
        hook=m.train_optimizer.register_step_pre_hook(before_adam)
        try:
            with patch.object(h.npu_rnn,'gru_layer_forward',candidate),patch.object(effective_vjp._WeightVJP,'backward',staticmethod(trace.backward)):
                cls.train_epoch(m,[batch])
        except BeforeAdam:pass
        finally:
            hook.remove()
            for handle in handles:handle.remove()
        assert not m.train_optimizer.state and h.initial(m.GRU_model)==h.INITIAL
        emit('complete',parameter_updates=0,full_qruns=0,original_vs_observed_separate=True)
        raise h.TwoStepsComplete
    m.train_epoch=audit
    try:m.fit(data)
    except h.TwoStepsComplete:return
    raise RuntimeError('missing diagnostic stop')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.preflight:preflight()
    else:main()
