#!/bin/bash
set -eo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 openlibing-DevEnv-446572 'bash -c "source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null; export PYTHONDONTWRITEBYTECODE=1; /usr/local/python3.12.13/bin/python3.12 -"' <<'READ_ONLY_PY'
"""Read trusted existing pandas archives only; no torch/model/checkpoint load."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
NEW=Path('/workspace/gru_alignment/fullcompat_v1_qrun_20261202/mlruns/475581482562320660/115bc9b201374fd4891e63d8f5351ecd/artifacts')
paths=[p for p in Path('/workspace/gru_alignment/gspec16_trainonly').rglob('pred.pkl') if 'de447b0b0e1f415989dd434e26eaaba1' in str(p)]
assert len(paths)==1,('GSPEC unique archive required',[str(p) for p in paths])
OLD=paths[0].parent
out={'new_source':str(NEW),'old_source':str(OLD),'checkpoint_loaded':False,'npu_initialized_by_script':False}
a=pd.read_pickle(NEW/'pred.pkl');b=pd.read_pickle(OLD/'pred.pkl');assert isinstance(a,pd.DataFrame) and isinstance(b,pd.DataFrame)
out['rows']=[len(a),len(b)];out['index_equal']=a.index.equals(b.index);out['duplicate_indices']=[bool(a.index.has_duplicates),bool(b.index.has_duplicates)]
if not out['index_equal'] or any(out['duplicate_indices']):
 print(json.dumps(dict(out,status='INDEX_CONTRACT_MISMATCH',index_names=[a.index.names,b.index.names]),sort_keys=True));raise SystemExit(0)
x=a['score'].to_numpy(dtype='float64');y=b['score'].to_numpy(dtype='float64');assert np.isfinite(x).all() and np.isfinite(y).all()
def stats(x,y):
 z=x-y;return {'rms':float(np.sqrt(np.mean(z*z))),'mae':float(np.mean(np.abs(z))),'max_abs':float(np.max(np.abs(z))),'mismatch_count':int(np.count_nonzero(z))}
out['score_diff']=stats(x,y);out['score_dtypes']=[str(a.score.dtype),str(b.score.dtype)];assert 'datetime' in a.index.names
out['ranking']={}
for method in ['first','average']:
 ra=a['score'].groupby(level='datetime').rank(method=method,ascending=False);rb=b['score'].groupby(level='datetime').rank(method=method,ascending=False);bad=ra.ne(rb);days=bad.groupby(level='datetime').any();out['ranking'][method]={'different_rows':int(bad.sum()),'different_days':int(days.sum()),'days':int(len(days)),'first_different_day':str(days[days].index[0]) if days.any() else None}
out['ties']={'new':int(a.groupby(level='datetime').score.apply(lambda s:s.duplicated(keep=False).sum()).sum()),'old':int(b.groupby(level='datetime').score.apply(lambda s:s.duplicated(keep=False).sum()).sum())}
out['report']={}
rn=NEW/'portfolio_analysis/report_normal_1day.pkl';ro=OLD/'portfolio_analysis/report_normal_1day.pkl'
if rn.exists() and ro.exists():
 aa=pd.read_pickle(rn);bb=pd.read_pickle(ro);out['report_index_equal']=aa.index.equals(bb.index)
 if out['report_index_equal']:
  for name in aa.select_dtypes(include='number').columns.intersection(bb.select_dtypes(include='number').columns):
   u=aa[name].to_numpy(dtype='float64');v=bb[name].to_numpy(dtype='float64');valid=np.isfinite(u)&np.isfinite(v);out['report'][name]={'finite_pairs':int(valid.sum()),'nonfinite_pairs':int((~valid).sum()),**stats(u[valid],v[valid])} if valid.any() else {'finite_pairs':0}
else:out['report_missing']=[str(p) for p in [rn,ro] if not p.exists()]
out['actual_order_or_position_differences']='UNKNOWN: positions accessor/config not loaded; ranks do not prove trades'
print(json.dumps(out,sort_keys=True,allow_nan=False))

READ_ONLY_PY
