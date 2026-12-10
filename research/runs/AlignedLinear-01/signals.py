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
orig=pd.read_pickle('/workspace/alstm_phase2/Stage1_last_gap_native16/pred.pkl').iloc[:,0]
label=pd.read_pickle(art/'label.pkl').iloc[:,0]
assert ix.equals(orig.index) and ix.is_unique and len(ix)==261207
assert label.index.is_unique and label.index.isin(ix).all()
def fingerprint():
    return sha(json.dumps({k:[str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())] for k,t in net.named_parameters()},sort_keys=True).encode())
finger=fingerprint()
assert finger=='01ae0ab3ae04b236035da3bffa77ac28811e79dc28fe71725bd5cbee2ce095f0'
assert sha(pd.util.hash_pandas_object(ix).values.tobytes())=='6df9e09f9480278ee0844442b7502a6667690d29f088f5859b3962ab2fcbd8ec'
assert model.seed==20261123 and isinstance(net.rnn,torch.nn.GRU) and net.rnn.hidden_size==64

assert not net.training and len(ix)%16000==5207
data=to_infer_device(test.to_numpy()[:,:,:-1],model.device,use_fp16=False,cache=InferTensorCache())

from explicit_mm import external_only
from qlib.contrib.model import npu_rnn
assert torch.npu.matmul.cube_math_type is None
native = npu_rnn.gru_layer_forward
records, outputs = [], []
start = time.perf_counter()
torch.npu.synchronize()
torch.npu.reset_peak_memory_stats()
try:
    with torch.no_grad(), external_only(net, records):
        for i in range(0,len(ix),16000):
            outputs.append(net(data[i:i+16000]).cpu().numpy().ravel())
            assert npu_rnn.gru_layer_forward is native and torch.npu.matmul.cube_math_type is None and not torch.npu.matmul.allow_hf32
finally:
    partial=np.concatenate(outputs) if outputs else np.empty(0,np.float32)
    pred=pd.Series(partial,index=ix[:len(partial)],name='score')
    pred.to_frame().to_pickle('pred.pkl')
    checks={'parameter_identity':fingerprint()==finger,
            'ordered_index':pred.index.equals(orig.index),
            'finite':bool(np.isfinite(pred).all()),
            'batch_count_and_shape':[r['batch'] for r in records]==[[16000,20,20]]*16+[[5207,20,20]],
            'labels_unique':label.index.is_unique,
            'executed_fp32_mm0':len(records)==17 and all(r.get('mode')==0 and r.get('dtype')=='torch.float32' and r.get('execute_rc')==0 and r['right']['stride']==[1,20] for r in records),
            'scope_restored':npu_rnn.gru_layer_forward is native and not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None}
    result=dict(candidate='MSPEC16-AlignedLinear-Mm0Infer',samples=len(pred),
                parameter_fingerprint=finger,checks=checks,batches=records,
                prediction_seconds=time.perf_counter()-start, total_seconds=time.perf_counter()-wall_started,
                peak_bytes=torch.npu.max_memory_allocated())
    Path('signal_result.json').write_text(json.dumps(result,indent=2))
assert all(checks.values()),checks
ic,ric=calc_ic(pred,label)
ic.to_pickle('ic.pkl');ric.to_pickle('ric.pkl')
metrics={'IC':repr(float(ic.mean())),'ICIR':repr(float(ic.mean()/ic.std())),
         'Rank IC':repr(float(ric.mean())),'Rank ICIR':repr(float(ric.mean()/ric.std()))}
result.update(metrics=metrics,days=len(ic))
result['checks']['days']=len(ic)==len(ric)==871
Path('signal_result.json').write_text(json.dumps(result,indent=2))
assert result['checks']['days']
