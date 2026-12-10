"""Verify installed standard-entry identity; never instantiates a model or starts training."""
import importlib, pathlib, sys, shutil, hashlib, json
from ruamel.yaml import YAML
root=pathlib.Path(__file__).resolve().parents[1]
cfg=YAML(typ='safe').load((root/'examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml').read_text())
module=cfg['task']['model']['module_path'];assert module=='qlib.contrib.model.alstm_mspec07'
assert cfg['task']['model']['kwargs']['seed']==20261123
paths={}
for name in ['qlib',module,'qlib.contrib.model.pytorch_alstm_ts','qlib.contrib.model.npu_rnn']:
 m=importlib.import_module(name);p=pathlib.Path(m.__file__).resolve();paths[name]=str(p)
 assert p.is_relative_to(pathlib.Path(sys.prefix).resolve()),('Installed branch import required',name,str(p),sys.prefix)
checks={'qlib.contrib.model.pytorch_alstm_ts':'24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897','qlib.contrib.model.npu_rnn':'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'}
for name,sha in checks.items():assert hashlib.sha256(pathlib.Path(paths[name]).read_bytes()).hexdigest()==sha
qrun=shutil.which('qrun');assert qrun and pathlib.Path(qrun).is_relative_to(pathlib.Path(sys.prefix))
import torch, torch_npu
assert not torch.npu.is_initialized(),'Preflight must not initialize NPU'
print(json.dumps({'python':sys.executable,'qrun':qrun,'paths':paths,'default':'MSPEC-07','seed':20261123,'npu_initialized':False,'status':'PASS'},indent=2))
