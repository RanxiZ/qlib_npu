"""CPU-only initialization and configuration checks; no NPU tensors or training."""
import ast,hashlib,importlib.util,json,random,sys
from pathlib import Path
import numpy as np
import torch
root=Path(sys.argv[1]);pkg=root/'qlib/contrib/model/tcn_npu_v102'
ns={'torch':torch};tree=ast.parse((pkg/'runtime.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='seed_key');exec(compile(ast.Module(body=[fn],type_ignores=[]),'seed_key','exec'),ns)
assert ns['seed_key'](0)==0 and ns['seed_key'](20261117)==20261117
class NormalNPU:
 def initial_seed(self):return 0x123456789abcdef0
old=getattr(torch,'npu',None);torch.npu=NormalNPU()
assert ns['seed_key'](None)==0x123456789abcdef0
if old is None:del torch.npu
else:torch.npu=old
spec=importlib.util.spec_from_file_location('initialization',pkg/'initialization.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def create(seed):
 if seed is not None:torch.manual_seed(seed);np.random.seed(seed)
 model=torch.nn.Sequential(torch.nn.utils.weight_norm(torch.nn.Conv1d(20,32,7)),torch.nn.utils.weight_norm(torch.nn.Conv1d(32,32,7)))
 before=torch.get_rng_state().clone();nr=np.random.get_state();mod.initialize(model)
 assert torch.equal(before,torch.get_rng_state()) and np.array_equal(nr[1],np.random.get_state()[1])
 return hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in model.parameters())).hexdigest()
for seed in (0,20261117,7):assert create(seed)==create(seed)
assert create(0)!=create(7);assert create(None)!=create(None)
yaml=(root/'examples/benchmarks/TCN/workflow_config_tcn_Alpha158.yaml').read_text();assert 'seed: null' in yaml
for f in pkg.rglob('*.py'):
 compile(f.read_text(),str(f),'exec')
 assert '20261117' not in f.read_text() and '/workspace/TCN_' not in f.read_text() and '/tmp/' not in f.read_text(),f
print('CPU_PREFLIGHT_PASS seed=None runtime state, seed=0, explicit repeatability, different-seed initialization, RNG-neutral common_init, no hidden historical seed, syntax')
