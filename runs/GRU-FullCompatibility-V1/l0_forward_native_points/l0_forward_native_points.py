"""Proposed E01 real training-forward point witness. No backward/Adam/qrun."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
FIX=Path('/workspace/gru_alignment/fullcompat_queue_fix_20261201')
BASE=Path('/workspace/gru_alignment/fullcompat_effective_20261201_v1')
os.chdir(BASE);sys.path[:0]=[str(FIX),str(BASE)]
import l0_scope_evidence as frozen
h,torch=frozen.h,frozen.torch
GOLDEN={'sequence':{'indices':[0,341333,682666,1023999],'values':[0.04257328435778618,0.10502011328935623,-0.11330891400575638,-0.20141206681728363]},
        'final':{'indices':[0,34133,68266,102399],'values':[-0.09362909197807312,0.04342601075768471,0.031829651445150375,-0.20141206681728363]}}
A_SEQUENCE=[0.042572446167469025,0.10500150918960571,-0.11331991106271744,-0.2014250010251999]

def emit(tag,**data):print('L0_NATIVE_POINT',tag,json.dumps(data,sort_keys=True,allow_nan=False),flush=True)

def preflight():
    assert Path(frozen.__file__).resolve()==FIX/'l0_scope_evidence.py'
    assert h.sha((FIX/'l0_scope_evidence.py').read_bytes())=='9cda2a19983bba69a4d23b2cc487498c351fee0db4a758f642c5e7ee5f2e3f3e'
    return frozen.preflight()

def main():
    assert os.environ['MODEL_DEVICE_QUEUE_OWNER']=='GRU'
    compute,cell=preflight();cls=h.load_frozen_model();cfg=h.YAML(typ='safe').load(h.CONFIG)
    h.qlib.init(**cfg['qlib_init']);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    m=h.init_instance_by_config(cfg['task']['model']);dataset=h.init_instance_by_config(cfg['task']['dataset'])
    assert h.initial(m.GRU_model)==h.INITIAL and not m.train_optimizer.state
    candidate=frozen.FullCompatibility(h.mixed_fused_layer,cell,compute);epoch=cls.train_epoch
    class StopBeforeBackward(Exception):pass
    def audit(loader):
        batch=next(iter(loader));assert h.digest(batch[0][:,:,:-1].float().contiguous())==h.FIRST_BATCH
        before=h.initial(m.GRU_model);rng=h.rng();seq=[];pred=[];input_meta=[]
        def layer(x,wi,wh,bi,bh):
            out=(candidate.baseline(x,wi,wh,bi,bh) if wi.shape[1]==20 else candidate(x,wi,wh,bi,bh))
            seq.append(out.detach().clone());return out
        def observe(model,args,y):
            x=args[0];input_meta.append(dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device),training=model.training))
            pred.append(y.detach().clone())
        handle=m.GRU_model.register_forward_hook(observe)
        original_loss=m.loss_fn
        def block_adam(*_):raise RuntimeError('Unexpected path reached Adam; update blocked')
        adam_guard=m.train_optimizer.register_step_pre_hook(block_adam)
        stopped=False
        def loss(*args,**kw):
            value=original_loss(*args,**kw)
            assert len(seq)==2 and len(pred)==1 and len(input_meta)==1 and not candidate.dw_calls
            assert input_meta[0]['shape']==[800,20,20] and input_meta[0]['training']
            assert all(tuple(s.shape)==(800,20,64) for s in seq)
            tensors={'sequence':seq[1].detach().cpu().contiguous(),'final':torch.stack((seq[0][:,-1],seq[1][:,-1])).detach().cpu().contiguous()}
            b_l0=seq[0].detach().cpu().contiguous()
            actual_b_sha={'L0':h.sha(b_l0.numpy().tobytes()),'L1':h.sha(tensors['sequence'].numpy().tobytes())}
            expected_b_sha={'L0':'2b664ba454959f41beb8e73fa7c5d1fd7da6105bc6d357f48db3edc4818d10d2',
                            'L1':'80740e0f0d9bf3064a4bdb44e76c8b9aec2e484affe11dc649e2826447b13702'}
            emit('forward_identity',actual_B_sha=actual_b_sha,expected_FIFO163_B_sha=expected_b_sha,
                 initial_state=h.INITIAL,first_batch=h.FIRST_BATCH,input_layout=input_meta[0],
                 both_layer_match=actual_b_sha==expected_b_sha)
            assert actual_b_sha==expected_b_sha,'B forward identity drift; STOP before native point scoring'
            for name,x in tensors.items():
                golden=GOLDEN[name];observed=x.flatten()[golden['indices']].double();target=torch.tensor(golden['values'],dtype=torch.float64)
                diff=observed-target
                data=dict(name=name,shape=list(x.shape),full_sha=h.sha(x.numpy().tobytes()),indices=golden['indices'],npu=observed.tolist(),a100=target.tolist(),sample_rms=float(diff.square().mean().sqrt()),sample_max=float(diff.abs().max()),native_whole_tensor_error='UNKNOWN; only native selected points available')
                if name=='sequence':
                    data['FIFO163_B_fullSHA_matches']=data['full_sha']=='80740e0f0d9bf3064a4bdb44e76c8b9aec2e484affe11dc649e2826447b13702'
                    data['bridge_limit']='If false, do not attach current point error to old FIFO163 B; keep observation/context difference explicit'
                    old=torch.tensor(A_SEQUENCE,dtype=torch.float64)-target
                    data.update(historical_A_sample_rms=float(old.square().mean().sqrt()),A_bridge='FIFO163 A whole top-layerSHA equals FIFO143 native_sample sequenceSHA81a46184337795ff517ddb610c51c8419d1bf363f9a6db15cdce244384fa493d; no currentA rerun')
                emit('forward_sample',**data)
            emit('training_forward',initial_state=h.INITIAL,first_batch=h.FIRST_BATCH,input_layout=input_meta[0],loss=float(value),loss_a100='UNKNOWN',pred_summary=frozen.summary(pred[0].detach().cpu().contiguous()),
                 observation='normal train_epoch forward and realLoss; retained complete sequence snapshots and CPU readback; no backward',RNA_dw_calls=0)
            raise StopBeforeBackward
        try:
            with patch.object(h.npu_rnn,'gru_layer_forward',layer),patch.object(m,'loss_fn',loss):
                try:epoch(m,[batch])
                except StopBeforeBackward:stopped=True
        finally:
            handle.remove();adam_guard.remove()
        assert stopped,'Expected realLoss forward stop missing'
        assert h.initial(m.GRU_model)==before==h.INITIAL and not m.train_optimizer.state and not candidate.dw_calls
        assert h.same_rng(rng,h.rng())
        emit('complete',updates=0,backward_calls=0,arms=1,rng_unchanged=True,initial_unchanged=True,optimizer_empty=True,
             scoring='forward selected-point native error only; not trueLoss/gradient/business accuracy')
        raise h.TwoStepsComplete
    m.train_epoch=audit
    try:m.fit(dataset)
    except h.TwoStepsComplete:return
    raise RuntimeError('planned stop missing')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:preflight()
    else:main()
