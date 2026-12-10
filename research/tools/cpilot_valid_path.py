"""C-Pilot fixed-weight validation panel. The first/middle/last sessions are selected without scores."""
from pathlib import Path
import copy, hashlib, io, json, pickle
import numpy as np
import torch, torch_npu, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config as make
from qlib.contrib.model.npu_rnn import gru_layer_forward
from qlib.contrib.model import pytorch_alstm_ts as mod
root=Path.cwd().parent
rid='c5607e531b8244688fedc273939e697b'
ck,=(root/'run01').glob(f'mlruns/*/{rid}/artifacts/params.pkl')
assert hashlib.sha256(ck.read_bytes()).hexdigest()=='035a6c541a5756f98863254e7c8bbcb5e881431499854a2fa271759eae27a64d'
assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
class Reader(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n)==('torch.storage','_load_from_bytes'):
            return lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(m,n)
with ck.open('rb') as f: model=Reader(f).load()
ref=model.ALSTM_model.cpu().double().eval()
net=copy.deepcopy(ref).float().to('npu:0').eval()
assert not model.use_fp16 and not torch.npu.matmul.allow_hf32 and torch.npu.conv.allow_hf32
torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
cfg=YAML(typ='safe',pure=True).load((root/'seeded.yaml').read_text())
qlib.init(**cfg['qlib_init']);ds=make(cfg['task']['dataset'])
v=ds.prepare('valid',col_set=['feature','label'],data_key='infer');v.config(fillna_type='ffill+bfill')
idx=v.get_index(); dates=idx.get_level_values('datetime');sessions=dates.unique().sort_values()
def cpu(x):return x.detach().cpu().double()
def layer(r,i):
    return [getattr(r,f'{s}_l{i}') for s in ('weight_ih','weight_hh','bias_ih','bias_hh')]
def oracle_layer(i):
    m=torch.nn.GRU(64,64,batch_first=True).double()
    m.load_state_dict(dict(zip(m.state_dict(),layer(ref.rnn,i))))
    return m.eval()
def score(h):
    return ref.fc_out(torch.cat([h[:,-1],(ref.att_net(h)*h).sum(1)],1)).flatten()
r0,r1=oracle_layer(0),oracle_layer(1)
records=[]
with torch.no_grad():
    for day in (sessions[0],sessions[len(sessions)//2],sessions[-1]):
        selected=np.flatnonzero(dates==day);n=len(selected);assert 1<n<=model.pred_batch_size
        ids=np.r_[selected,np.flatnonzero(dates!=day)[:model.pred_batch_size-n]]
        x=torch.tensor(v[ids][:,:,:-1].copy()).float();xd=x.to('npu');z=net.net(xd)
        l=gru_layer_forward(z,*layer(net.rnn,0));h=gru_layer_forward(l,*layer(net.rnn,1))
        att=net.att_net(h);weighted=(att*h).sum(1);rep=torch.cat([h[:,-1],weighted],1)
        q=net.fc_out(rep).flatten();assert torch.equal(q,net(xd))
        a=ref.net(x[:n].double());L=r0(a)[0];H=r1(L)[0];oracle=ref(x[:n].double())
        assert (score(H)-oracle).abs().max()<1e-13
        from_project=r1(r0(cpu(z[:n]))[0])[0];from_lower=r1(cpu(l[:n]))[0];hd=cpu(h[:n]);w=ref.fc_out.weight.flatten()
        exact=ref.fc_out(cpu(rep[:n])).flatten();rounded=exact.float().double()
        native=cpu(q[:n]);a0=score(H);a1=score(from_project);a2=score(from_lower);a3=score(hd)
        last=(hd[:,-1]-H[:,-1])@w[:64]
        terms={'projection':a1-a0,'lower_gru':a2-a1,'upper_gru':a3-a2,'attention_local':exact-a3,'output_cast':rounded-exact,'linear_kernel':native-rounded}
        assert (sum(terms.values())-(native-oracle)).abs().max()<1e-13
        order=torch.argsort(oracle);gaps=oracle[order[1:]]-oracle[order[:-1]];positive=torch.where(gaps>0)[0];by_gap=positive[torch.argsort(gaps[positive])]
        def stats(e):return dict(rms=float(e.square().mean().sqrt()),mae=float(e.abs().mean()),max_abs=float(e.abs().max()))
        def adjacent(t):return t[order[1:]]-t[order[:-1]]
        err=native-oracle
        row=dict(day=str(day.date()),n=n,batch=len(ids),dtype=str(q.dtype),lower_hidden=stats(cpu(l[:n])-L),top_hidden=stats(hd-H),last_hidden=stats(hd[:,-1]-H[:,-1]),output=stats(err),gap=stats(adjacent(err)),terms={k:dict(gap=stats(adjacent(e)),ideal_remaining=stats(adjacent(err-e))) for k,e in terms.items()},hidden_branch_gap={k:stats(adjacent(e)) for k,e in {'last_direct':last,'sequence_via_attention':a3-a0-last}.items()},pairs=[])
        for i in [by_gap[0],by_gap[len(by_gap)//2]]:
            row['pairs'].append(dict(stocks=[str(idx[selected[j]][idx.names.index("instrument")]) for j in (order[i],order[i+1])],reference=float(gaps[i]),production=float(adjacent(native)[i]),terms={k:float(adjacent(e)[i]) for k,e in terms.items()}))
        records.append(row)
Path('result.json').write_text(json.dumps(records));print('RESULT',json.dumps(records))
