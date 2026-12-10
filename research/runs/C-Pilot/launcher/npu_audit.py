"""Read settled recorder and compare the same platform's original scores and trade fields."""
from pathlib import Path
import json,hashlib,os
import pandas as pd
import numpy as np

root=Path('/workspace/alstm_phase2/C-Pilot')
sha=lambda b:hashlib.sha256(b).hexdigest()
s=Path('/workspace/alstm_B_five_20261125/rank_b.py').read_text()
assert sha(s.encode())=='ac4054523cc26940054f62b253e7e65b12caabfa5b21422a86c64211c3cc8801'
exec(s[s.index('def business'):s.index('cfg=YAML')])
art,=(root/'run01/mlruns').glob('*/*/artifacts')
old,=Path('/tmp/alstm_B02.V6q2U7/mlruns').glob('*/a4138b480c914bb08f14e380b2124d23/artifacts')
def load(folder):
    p=folder/'portfolio_analysis'
    pred=pd.read_pickle(folder/'pred.pkl').iloc[:,0].sort_index()
    rank=pred.groupby(level='datetime').rank()
    assert len(rank)==261207 and rank.index.is_unique
    sig=business(pd.read_pickle(p/'positions_normal_1day.pkl'),pd.read_pickle(p/'indicators_normal_1day_obj.pkl'))
    return rank,pd.read_pickle(folder/'sig_analysis/ric.pkl').sort_index(),sig
r,ric,biz=load(art); ref,base,oldbiz=load(old)
assert r.index.equals(ref.index) and ric.index.equals(base.index)
delta=r.ne(ref)
monitor=(root/'run01/device.jsonl').read_text().splitlines()
print(json.dumps(dict(business=biz,baseline_business=oldbiz,rank_sha=sha(pd.util.hash_pandas_object(r,index=True).values.astype('<u8').tobytes()),rank_rows_changed=int(delta.sum()),rank_days_changed=int(delta.groupby(level='datetime').any().sum()),ric_days_changed=int(ric.ne(base).sum()),rank_mean=float(ric.mean()),rank_sd=float(ric.std()),samples=len(r),days=len(ric),monitor_samples=len(monitor)-1,post=monitor[-1],checkpoint_bytes=(art/'params.pkl').stat().st_size,checkpoint_sha=sha((art/'params.pkl').read_bytes()),recorder_meta=(art.parent/'meta.yaml').read_text())))
