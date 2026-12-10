set -eo pipefail
cd /workspace/qlib_alstm_github_1902eb3
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
w=$(mktemp -d /tmp/alstm_seed_entry.XXXXXX); cd "$w"
export PYTHONHASHSEED=0
/usr/local/python3.12.13/bin/python3.12 -u - <<'PY'
from pathlib import Path
import hashlib,json,sys,os
import numpy as np,torch,torch_npu
from qlib.cli import run as cli
from qlib.contrib.model import pytorch_alstm_ts as mod
from torch.utils.data import BatchSampler
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path('/workspace/qlib_alstm_github_1902eb3'); y=cli.YAML(typ='safe',pure=True)
old=Path('/workspace/alstm_B_five_20261125/seeded.yaml')
cfg=y.load((root/'examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml').read_text())
cfg['task']['model']['kwargs']['seed']=20261123; assert cfg==y.load(old.read_text())
print('CONFIG',sha(old.read_bytes()),mod.__file__,sha(Path(mod.__file__).read_bytes()),'hashseed',os.getenv('PYTHONHASHSEED'),flush=True)
orig=BatchSampler.__iter__
def observed(self):
 h=hashlib.sha256(); n=0
 for batch in orig(self):
    h.update(np.asarray(batch,dtype='<i8').tobytes()); n+=len(batch); yield batch
 print('ORDER',n,len(self),len(self.sampler)-n,h.hexdigest(),flush=True)
BatchSampler.__iter__=observed
class Done(Exception):pass
def before_update(m,loader):
 net=m.ALSTM_model; parts={k:{n:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
 print('INIT',sha(json.dumps(parts,sort_keys=True).encode()),m.seed,m.device,type(m.train_optimizer).__name__,len(m.train_optimizer.state),flush=True)
 for i,batch in enumerate(loader):
    if i==0: print('FIRST',[(list(v.shape),str(v.dtype),sha(v.contiguous().numpy().tobytes())) for v in batch],flush=True)
 raise Done()
mod.ALSTM.train_epoch=before_update
sys.argv=['qrun',str(old)]
try:cli.run()
except Done:print('STOP_BEFORE_FIRST_UPDATE',flush=True)
else:raise RuntimeError('diagnostic boundary missing')
PY
