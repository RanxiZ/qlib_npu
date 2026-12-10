from pathlib import Path
import json,hashlib,time,subprocess,re,pickle,io
import numpy as np, torch, torch_npu, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model.npu_rnn import rnn_forward
while 'No running processes' not in subprocess.check_output(['npu-smi','info'],text=True):time.sleep(15)
torch.npu.matmul.allow_hf32=False
root=Path('/workspace/gru_alignment')
cfg=YAML(typ='safe').load(root/'GRU-N01_qf3bn2t1/npu.yaml');qlib.init(**cfg['qlib_init'])
net=init_instance_by_config(cfg['task']['model']).GRU_model.eval()
v=init_instance_by_config(cfg['task']['dataset']).prepare('valid',col_set=['feature','label'],data_key='infer')
v.config(fillna_type='ffill+bfill');idx=v.get_index();dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
ids=np.concatenate([sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32] for j in np.linspace(0,len(days)-1,8,dtype=int)])
x=torch.from_numpy(np.ascontiguousarray(v[ids][:,:,:-1]));assert x.dtype==torch.float32
def digest(t):return hashlib.sha256(t).hexdigest()
print('panel',digest(x.numpy().tobytes()),digest(str(idx[ids].tolist()).encode()),flush=True)
class Reader(pickle.Unpickler):
 def find_class(self,m,n):
    if (m,n)==('torch.storage','_load_from_bytes'):return lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
    return super().find_class(m,n)
with torch.no_grad():
 for name in ['init','best']:
    if name=='best':
        art,=(root/'D_Pilot_01/formal').glob('mlruns/*/1753ae8ac4e74dee9e1d10817a21641d/artifacts/params.pkl')
        with art.open('rb') as f:net=Reader(f).load().GRU_model.npu().eval()
    h=hashlib.sha256()
    for k,t in net.state_dict().items():h.update(k.encode()+bytes(1)+t.cpu().numpy().tobytes())
    if name=='init':assert h.hexdigest()=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
    z=net.fc_out(rnn_forward(net.rnn,x.npu())[:,-1]).flatten().cpu()
    r=net.cpu().double();ref=r.fc_out(r.rnn(x.double())[0][:,-1]).flatten()
    print('panel_result',json.dumps(dict(name=name,weights=h.hexdigest(),score=z.tolist(),reference=ref.tolist())),flush=True)
