set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONDONTWRITEBYTECODE=1
cd /tmp
for mode in native historical; do
 npu-smi info | grep -q 'No running processes found in NPU 0' || { echo BUSY; exit 2; }
 if [ "$mode" = native ]; then export PYTHONHASHSEED=0; else export PYTHONHASHSEED=20261123; fi
 MODE=$mode /usr/local/python3.12.13/bin/python3.12 -u - <<'PY'
import sys,os,numpy as np,pandas as pd,random,torch,torch_npu,hashlib
from pathlib import Path
from qlib.cli import run as cli
from qlib.contrib.model import pytorch_alstm_ts as mod
from torch.utils.data import RandomSampler,SequentialSampler,BatchSampler
# A read-only boundary in place of fit, so execution cannot update any parameter.
def inspect(m,dataset,**kwargs):
 lens=[]; sha=lambda a:hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()
 for seg in ['train','valid','test']:
    d=dataset.prepare(seg,col_set=['feature','label'],data_key='infer' if seg=='test' else 'learn');d.config(fillna_type='ffill+bfill');lens.append(len(d))
    print('DATA',os.getenv('MODE'),seg,len(d),*[sha(x) for x in (d.data_arr,d.idx_arr,d.idx_map,pd.util.hash_pandas_object(d.get_index()).values)])
 print('CPU_RNG',sha(torch.get_rng_state().numpy()))
 for epoch in range(13):
    for name,n,s in [('update',lens[0],RandomSampler),('train_eval',lens[0],RandomSampler),('valid',lens[1],SequentialSampler)]:
        # Native DataLoader creates a base seed before the sampler iterator first yields.
        base=int(torch.empty((),dtype=torch.int64).random_()); h=hashlib.sha256()
        for x in BatchSampler(s(range(n)),800,True):h.update(np.asarray(x,dtype='<i8').tobytes())
        print('MODELED',os.getenv('MODE'),epoch,name,base,h.hexdigest())
 raise Boundary()
class Boundary(Exception):pass
mod.ALSTM.fit=inspect
cfg='/workspace/alstm_B_five_20261125/seeded.yaml'
if os.getenv('MODE')=='historical':
 random.seed(20261123);np.random.seed(20261123);torch.manual_seed(20261123);torch.npu.manual_seed_all(20261123)
try:
 if os.getenv('MODE')=='native':
    sys.argv=['qrun',cfg];cli.run()
 else:cli.workflow(cfg)
except Boundary:print('NO_UPDATE',os.getenv('MODE'))
PY
done
