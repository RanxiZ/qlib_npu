import os,hashlib,json,importlib.util,sys
from pathlib import Path
import torch,torch_npu
from qlib.cli import run
from qlib.contrib.model import npu_rnn,pytorch_alstm_ts as mod
from identity import read_revision
from first_layer import input_projection_only
from l1_input_rna import l1_training_projection
assert not torch.npu.is_initialized()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('/workspace/alstm_B_five_20261125/seeded.yaml')=='5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601'
assert sha(mod.__file__)=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
assert sha(npu_rnn.__file__)=='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
m=Path('release/manifest.json'); d=read_revision(m,'73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce')
spec=importlib.util.spec_from_file_location('preflight_cell',m.resolve().parent/d['wrapper']); c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
c._library()
assert not torch.npu.is_initialized()
for f in Path('.').glob('*.py'): compile(f.read_bytes(),str(f),'exec')
# Validate collector dependencies without opening a model or initializing NPU.
import numpy,pandas
from qlib.contrib.evaluate import risk_analysis
old=list(Path('/workspace/alstm_B_five_20261125/run10/mlruns').glob('*/f9ec2d85cfc44abea5041e135b0b3165/artifacts'))
assert len(old)==1
assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
print('RNA_PREFLIGHT_OK',json.dumps(dict(cwd=str(Path.cwd()),python=sys.executable,torch=torch.__version__,torch_npu=torch_npu.__version__,module=mod.__file__,rnn=npu_rnn.__file__,manifest=sha(m),npu_initialized=torch.npu.is_initialized())),flush=True)
