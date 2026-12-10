"""Run on the NPU host with the archived production recorder."""
import hashlib, json, time
wall_started=time.perf_counter()
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch_npu, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model import npu_rnn
from qlib.contrib.model.pytorch_alstm_ts import to_infer_device, InferTensorCache
from qlib.contrib.eva.alpha import calc_ic

base=Path('/workspace/alstm_B_five_20261125')
art,=Path('/workspace/alstm_phase2/MSPEC16_full/mlruns').glob('*/61a079632b7549589e8d9fea0f266c42/artifacts')
cfg=YAML(typ='safe',pure=True).load((base/'seeded.yaml').read_text())
qlib.init(**cfg['qlib_init'])
sha=lambda b: hashlib.sha256(b).hexdigest()
assert sha((art/'params.pkl').read_bytes())=='c1720d469cca2f8096d6b2fa7c1585d5b18f849eab7747d337fd1155f33d182f'
from qlib.contrib.model import pytorch_alstm_ts as mod
assert sha(Path(mod.__file__).read_bytes())=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
assert sha((base/'seeded.yaml').read_bytes())=='5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
model=pd.read_pickle(art/'params.pkl')
net=model.ALSTM_model.to(model.device).eval()
assert net.rnn.num_layers==2 and model.pred_batch_size==16000 and not model.use_fp16 and not torch.npu.matmul.allow_hf32
test=init_instance_by_config(cfg['task']['dataset']).prepare('test',col_set=['feature','label'],data_key='infer')
test.config(fillna_type='ffill+bfill')
ix=test.get_index()
orig=pd.read_pickle(art/'pred.pkl').iloc[:,0]
label=pd.read_pickle(art/'label.pkl').iloc[:,0]
assert ix.equals(orig.index) and ix.is_unique and len(ix)==261207
assert label.index.is_unique and label.index.isin(ix).all()
label=label.reindex(ix)
def fingerprint():
    return sha(json.dumps({k:[str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())] for k,t in net.named_parameters()},sort_keys=True).encode())
finger=fingerprint()
assert finger=='01ae0ab3ae04b236035da3bffa77ac28811e79dc28fe71725bd5cbee2ce095f0'
assert sha(pd.util.hash_pandas_object(ix).values.tobytes())=='6df9e09f9480278ee0844442b7502a6667690d29f088f5859b3962ab2fcbd8ec'
assert model.seed==20261123 and isinstance(net.rnn,torch.nn.GRU) and net.rnn.hidden_size==64

assert not net.training and len(ix)%16000==5207
data=to_infer_device(test.to_numpy()[:,:,:-1],model.device,use_fp16=False,cache=InferTensorCache())
from candidate import time_major_weighted
from common import build_common,tensor_sha as tsha
from collections import Counter
from torch_npu.profiler import profile,ProfilerActivity
from torch.profiler import record_function
Path('probe.started').touch(exist_ok=False)
def stats(value,reference):
    value=value.detach().cpu().double();reference=reference.double();d=value-reference
    rms=float(d.square().mean().sqrt());scale=float(reference.square().mean().sqrt())
    ids=torch.linspace(0,value.numel()-1,32,dtype=torch.int64)
    return dict(sha=tsha(value.float()),reference_sha=tsha(reference),rms=rms,max_abs=float(d.abs().max()),relative_rms=rms/scale if scale else None,abs_quantiles=torch.quantile(d.abs().flatten(),torch.tensor([.5,.95,.99],dtype=torch.float64)).tolist(),coords=value.flatten()[ids].tolist(),reference_coords=reference.flatten()[ids].tolist(),coordinate_ids=ids.tolist())
with torch.no_grad():
    h=npu_rnn.rnn_forward(net.rnn,net.net(data[:16000]));a=net.att_net(h);product=h*a;native=product.sum(1);alternative=time_major_weighted(h,a)
    y=net.fc_out(torch.cat((h[:,-1],native),1))[...,0]
    archived=pd.read_pickle('/workspace/alstm_phase2/Stage1_last_gap_native16/pred.pkl').iloc[:,0]
    assert np.array_equal(y.cpu().numpy(),archived.values[:16000]) and fingerprint()==finger and not torch.npu.matmul.allow_hf32
    ref=product.cpu().double().sum(1)
    actual=dict(shapes=[list(t.shape) for t in (h,a,product)],strides=[list(t.stride()) for t in (h,a,product)],native=stats(native,ref),time_major=stats(alternative,ref),changed=int((native!=alternative).sum()),max_change=float((native-alternative).abs().max()),scope='MSPEC16 real native-production panel; CPU sum of materialized FP32 products, not A100 truth')
    shared,refs=build_common(data[:800].cpu().contiguous(),mod.ALSTMModel)
    common=dict(operand_sha={k:tsha(v) for k,v in shared.items()},reference_sha={k:tsha(v) for k,v in refs.items()},arms={})
    for size in (800,16000):
        repeat=size//800;hc,pc,sc,zc=[shared[k].repeat(repeat,1,1).to(model.device) if shared[k].ndim==3 else shared[k].repeat(repeat,1).to(model.device) for k in ('H','P','S','Z')];wc,bc=shared['W'].to(model.device),shared['b'].to(model.device)
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU],record_shapes=True) as pr:
            with record_function('common.softmax'): sm=sc.softmax(1)
            with record_function('common.weighted.native'): wn=(hc*pc).sum(1)
            with record_function('common.weighted.time_major'): wt=time_major_weighted(hc,pc)
            with record_function('common.readout.native'): head=torch.nn.functional.linear(zc,wc,bc)
            torch.npu.synchronize()
        pr.export_chrome_trace(f'operators_{size}.json')
        events=json.loads(Path(f'operators_{size}.json').read_text());events=events['traceEvents'] if isinstance(events,dict) else events
        hardware={str(e['pid']) for e in events if e.get('name')=='process_name' and 'Ascend Hardware' in str(e.get('args'))}
        kernels=Counter(e['name'] for e in events if str(e.get('pid')) in hardware and e.get('ph')=='X')
        arm={name:stats(v,refs[key].repeat(repeat,*([1]*(refs[key].ndim-1)))) for name,key,v in [('softmax','softmax',sm),('weighted_native','weighted',wn),('weighted_time_major','weighted',wt),('readout_native','readout',head)]}
        for name,v in [('softmax',sm),('weighted_native',wn),('weighted_time_major',wt),('readout_native',head)]:
            arm[name]['coords_first800']=stats(v[:800],refs['softmax' if name=='softmax' else 'readout' if name=='readout_native' else 'weighted'])['coords']
        arm['hardware']=kernels.most_common(30);common['arms'][size]=arm
    assert fingerprint()==finger and not torch.npu.matmul.allow_hf32
    result=dict(actual=actual,common=common,seconds=time.perf_counter()-wall_started,peak_bytes=torch.npu.max_memory_allocated(),paired_A100='UNKNOWN pending native witness; CPU diagnostic reference is not production truth')
    Path('probe.json').write_text(json.dumps(result,indent=2));print('PROBE_RESULT',json.dumps({'actual_changed':actual['changed'],'actual_native_rms':actual['native']['rms'],'actual_time_major_rms':actual['time_major']['rms'],'common_operand_sha':common['operand_sha'],'seconds':result['seconds']}),flush=True)
