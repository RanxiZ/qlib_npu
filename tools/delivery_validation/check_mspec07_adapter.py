"""Dependency-free interface/scope regression; not a Torch or device test."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
import importlib.util
import sys
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'qlib/contrib/model'
pkg = ModuleType('_mspec_test'); pkg.__path__ = [str(MODEL)]
sys.modules[pkg.__name__] = pkg
flags = SimpleNamespace(allow_hf32=False)
events=[]
def linear(x,w,b=None):
    events.append((w, x.ndim, flags.allow_hf32))
    return x
F = SimpleNamespace(linear=linear)
def gru_layer_forward(x,wi,wh,bi,bh):
    F.linear(x,wi,bi)
    F.linear(SimpleNamespace(ndim=2),wh,bh)
    return x
cells = ModuleType('_mspec_test.npu_rnn'); cells.gru_layer_forward = gru_layer_forward
sys.modules[cells.__name__]=cells
class Base:
    def __init__(self):
        self.device=SimpleNamespace(type='npu')
        self.ALSTM_model=SimpleNamespace(rnn=SimpleNamespace(weight_ih_l0=object()))
    def run(self,phase):
        r=self.ALSTM_model.rnn
        cells.gru_layer_forward(SimpleNamespace(ndim=3,shape=(800,20,64)),r.weight_ih_l0, 'hh',None,None)
        assert not flags.allow_hf32
        cells.gru_layer_forward(SimpleNamespace(ndim=3,shape=(800,20,64)),'L1','hh',None,None)
        assert not flags.allow_hf32
        if phase=='raise':raise ValueError('injected')
        return phase
    def fit(self,phase='train+eval+best'):return self.run(phase)
    def predict(self,phase='production'):return self.run(phase)
base=ModuleType('_mspec_test.pytorch_alstm_ts');base.ALSTM=Base;base.torch=SimpleNamespace(npu=SimpleNamespace(matmul=flags))
sys.modules[base.__name__]=base
from _mspec_test.alstm_mspec07 import ALSTM
x=ALSTM(); keys=set(x.__dict__)
assert x.fit()=='train+eval+best'
assert x.predict()=='production'
assert set(x.__dict__)==keys  # no contexts/hooks/closure stored for serialization
for offset in (0,4):
    assert [e[2] for e in events[offset:offset+4]]==[True,False,False,False]
assert cells.gru_layer_forward is gru_layer_forward and not flags.allow_hf32
try:x.predict('raise')
except ValueError:pass
else:raise AssertionError('exception lost')
assert cells.gru_layer_forward is gru_layer_forward and not flags.allow_hf32
y=ALSTM();y.predict() # separate instance binds its own L0 object
assert events[-4][0] is y.ALSTM_model.rnn.weight_ih_l0
flags.allow_hf32=True
try:x.predict()
except ValueError:pass
else:raise AssertionError('native baseline guard absent')
flags.allow_hf32=False
x.device.type='cpu'
try:x.fit()
except RuntimeError:pass
else:raise AssertionError('unexpected fallback')
s=(ROOT/'runtime/seeded.yaml').read_text()
t=(ROOT/'examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml').read_text()
assert t==s.replace('module_path: qlib.contrib.model.pytorch_alstm_ts','module_path: qlib.contrib.model.alstm_mspec07')
assert hashlib.sha256((MODEL/'alstm_mspec07_projection.py').read_bytes()).hexdigest()=='36de0397a4bcc0c418626f508eb05af73776164066e5760bd7a27a4ab22748fe'
for n in ['pytorch_alstm_ts.py','npu_rnn.py']:
    assert (MODEL/n).read_bytes()==(ROOT/'runtime/qlib/contrib/model'/n).read_bytes()
print(json.dumps({'status':'PASS','scope':'dependency-free interface/flag/restoration/config tests; no Torch/model/device validation','checks':['fit+eval context','production context','only own L0 input flag','recurrent+L1 FP32','exception restoration','separate instances','no persistent context','baseline false guard','NPU required','YAML only module_path change','frozen helper exact SHA','base model+rnn byte preservation']},indent=2))
