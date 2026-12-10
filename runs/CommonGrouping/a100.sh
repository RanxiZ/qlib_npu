(
echo '===== A100_COPY_BEGIN: GRU_GROUP_PANEL ====='
u=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) && busy=$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader) && [ -n "$u" ] && [ -z "$busy" ] || { echo 'GPU 2 unavailable'; echo '===== A100_COPY_END: GRU_GROUP_PANEL ====='; exit 1; }
CUDA_VISIBLE_DEVICES="$u" NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 python3 - <<'PY'
from pathlib import Path
import base64,hashlib,time,copy,json,numpy as np,pandas as pd,torch,qlib
from torch.nn import functional as F
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
assert torch.backends.cudnn.enabled and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
torch.set_num_threads(1); torch.backends.mkldnn.enabled=False
cfg=YAML(typ='safe').load(Path('/tmp/gru_c_five_ekfydv9_/seeded.yaml')); qlib.init(**cfg['qlib_init'])
net=init_instance_by_config(cfg['task']['model']).GRU_model.eval()
v=init_instance_by_config(cfg['task']['dataset']).prepare('valid',col_set=['feature','label'],data_key='infer')
v.config(fillna_type='ffill+bfill');idx=v.get_index();dates=idx.get_level_values('datetime');days=dates.unique().sort_values()
ids=np.concatenate([sorted(np.flatnonzero(dates==days[j]),key=lambda i:idx[i][1])[:32] for j in np.linspace(0,len(days)-1,8,dtype=int)])
x=torch.from_numpy(np.ascontiguousarray(v[ids][:,:,:-1])); assert x.dtype==torch.float32
sha=lambda b:hashlib.sha256(b).hexdigest()
print('panel',sha(x.numpy().tobytes()),sha(str(idx[ids].tolist()).encode()),flush=True)
def score(net,x,group):
    if not group: return net.fc_out(net.rnn(x)[0][:,-1]).flatten()
    for l in range(2):
        wi,wh,bi,bh=[getattr(net.rnn,f'{k}_l{l}') for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
        gates=F.linear(x,wi,bi); h=x.new_zeros(len(x),64); seq=[]
        for t in range(x.shape[1]):
            i,j,k=gates[:,t].chunk(3,-1); a,b,c=F.linear(h,wh,bh).chunk(3,-1)
            r=(i+a).sigmoid(); z=(j+b).sigmoid(); n=(k+r*c).tanh(); h=(1-z)*n+z*h; seq.append(h)
        x=torch.stack(seq,1)
    return net.fc_out(x[:,-1]).flatten()
with torch.inference_mode():
    for tag in ('init','best'):
        if tag=='best':
            p,=Path('/tmp/gru_d_pilot_GVRcyQ/formal').glob('mlruns/*/9788da9dcfc1409fade7e3ee229ee553/artifacts/params.pkl')
            assert sha(p.read_bytes())=='da81d03546798e1b00f9824d70c2a4b902b432f43a92badd88548198933053b6'
            net=pd.read_pickle(p).GRU_model.eval()
        net.cuda(); state=sha(b''.join(k.encode()+bytes(1)+v.cpu().numpy().tobytes() for k,v in net.state_dict().items()))
        if tag=='init': assert state=='b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a'
        cpu=copy.deepcopy(net).cpu().double(); ref=score(cpu,x.double(),False); equiv=(score(cpu,x.double(),True)-ref).abs().max().item()
        assert equiv<1e-12; xd=x.cuda()
        for group in (False,True):
            score(net,xd,group); torch.cuda.synchronize(); start=time.monotonic()
            for _ in range(8): y=score(net,xd,group)
            torch.cuda.synchronize(); ms=125*(time.monotonic()-start); e=y.cpu().double()-ref
            print('scores',tag,int(group),ms,e.square().mean().sqrt().item(),equiv,base64.b85encode(y.cpu().numpy().astype('<f4').tobytes()).decode(),flush=True)
        print('reference',tag,base64.b85encode(ref.numpy().astype('<f8').tobytes()).decode(),flush=True)
PY
rc=$?; echo "exit=$rc"; echo '===== A100_COPY_END: GRU_GROUP_PANEL ====='; exit "$rc"
)
