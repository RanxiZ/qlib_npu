from pathlib import Path
import json,re,hashlib
import numpy as np,pandas as pd
here=Path.cwd()
art,=here.glob('mlruns/*/*/artifacts/pred.pkl')
art=art.parent
old,=Path('/workspace/alstm_B_five_20261125/run10/mlruns').glob('*/f9ec2d85cfc44abea5041e135b0b3165/artifacts')
def paths(art):
    pf=art/'portfolio_analysis'
    positions=pd.read_pickle(pf/'positions_normal_1day.pkl')
    obj=pd.read_pickle(pf/'indicators_normal_1day_obj.pkl')
    holds={d:{k:float(p.get_stock_amount(k)) for k in p.get_stock_list()} for d,p in positions.items()}
    def frames(fields):
        result={}
        for day,v in obj.order_indicator_his.items():
            df=pd.DataFrame({k:pd.Series(np.asarray(v.data[k].data),index=v.data[k].index.tolist()) for k in fields}).sort_index()
            result[day]=df
        return result
    return holds,frames(['amount','trade_dir']),frames(['deal_amount','trade_dir','trade_price'])
a,b=[pd.read_pickle(p/'pred.pkl').iloc[:,0].sort_index() for p in [art,old]]
assert a.index.equals(b.index) and len(a)==261207
diff=a.astype(float)-b.astype(float)
rank=a.groupby(level='datetime').rank()-b.groupby(level='datetime').rank()
business={}
for k,left,right in zip(['positions','orders','fills'],paths(art),paths(old)):
    assert left.keys()==right.keys()
    changed=sum((left[d]!=right[d] if k=='positions' else not left[d].equals(right[d])) for d in left)
    business[k]=[changed,len(left)]
M=art.parent/'metrics'
series={f.name:[line.split()[1] for line in f.read_text().splitlines()] for f in M.iterdir() if f.is_file()}
from qlib.contrib.evaluate import risk_analysis
bench=pd.read_pickle(art/"portfolio_analysis/report_normal_1day.pkl").bench
assert len(bench)==871
series.update({"1day.benchmark."+k:[repr(float(v))] for k,v in risk_analysis(bench,freq="1day").risk.items()})
import torch,torch_npu
net=pd.read_pickle(art/'params.pkl').ALSTM_model
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest={k:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for k,v in net.named_parameters()}
base_net=pd.read_pickle(old/'params.pkl').ALSTM_model
def params(net):
    return {k:v.detach().cpu().contiguous() for k,v in net.named_parameters()}
current,baseline=params(net),params(base_net)
assert current.keys()==baseline.keys() and len(current)==15
parameter_deltas={k:float((v-baseline[k]).abs().max()) for k,v in current.items()}
base_manifest={k:[str(v.dtype),list(v.shape),sha(v.numpy().tobytes())] for k,v in baseline.items()}
base_fingerprint=sha(json.dumps(base_manifest,sort_keys=True).encode())
assert base_fingerprint=='f57680adbcf6457871a0e390cadb4d1819cbb4a7f7e59016dc06da2bc80b3b12'
run10_logs=[]
for f in old.parents[3].glob('*.log'):
    if f.is_file() and 'best score:' in f.read_text(errors='replace'):
        run10_logs.append((f.name,f.read_text(errors='replace')))
if not run10_logs:
    for f in old.parents[3].rglob('*.log'):
        if f.is_file() and 'best score:' in f.read_text(errors='replace'):
            run10_logs.append((f.name,f.read_text(errors='replace')))
train_mse={name:re.findall(r' - train (-?[\d.]+), valid (-?[\d.]+)',txt) for name,txt in run10_logs}
assert len(manifest)==15
print(json.dumps(dict(parameter_deltas=parameter_deltas,run10_fingerprint=base_fingerprint,run10_mse=train_mse,fingerprint=sha(json.dumps(manifest,sort_keys=True).encode()),checkpoint=sha((art/'params.pkl').read_bytes()) ,id=art.parent.name,seconds=Path('seconds').read_text().strip(),series=series,pred_changed=int(diff.ne(0).sum()),pred_mae=float(diff.abs().mean()),pred_max=float(diff.abs().max()),rank_changed=int(rank.ne(0).sum()),rank_days=int(rank.ne(0).groupby(level='datetime').any().sum()),rank_max=float(rank.abs().max()),business=business)))
