#!/bin/bash
set -eo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 openlibing-DevEnv-446572 'bash -c "source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null; export PYTHONDONTWRITEBYTECODE=1; /usr/local/python3.12.13/bin/python3.12 -"' <<'READ_ONLY_PY'
from pathlib import Path
import json,sys,inspect,hashlib
import pandas as pd
NEW=Path('/workspace/gru_alignment/fullcompat_v1_qrun_20261202/mlruns/475581482562320660/115bc9b201374fd4891e63d8f5351ecd/artifacts')
paths=[p for p in Path('/workspace/gru_alignment/gspec16_trainonly').rglob('pred.pkl') if 'de447b0b0e1f415989dd434e26eaaba1' in str(p)]
assert len(paths)==1,('GSPEC archive ambiguity',[str(p) for p in paths])
OLD=paths[0].parent;name='portfolio_analysis/positions_normal_1day.pkl'
base={'new_source':str(NEW/name),'old_source':str(OLD/name),'checkpoint_loaded':False}
missing=[str(p) for p in [NEW/name,OLD/name] if not p.exists()]
if missing:print(json.dumps(dict(base,status='MISSING',missing=missing)));raise SystemExit(0)
a=pd.read_pickle(NEW/name);b=pd.read_pickle(OLD/name)
unexpected=[k for k in sys.modules if k=='torch' or k.startswith('torch_npu')]
base['torch_npu_modules_present']=unexpected
if unexpected:print(json.dumps(dict(base,status='MODULE_IMPORT_STOP',limitation='No accessors called after unexpected module import; no checkpointload/API invocation')));raise SystemExit(0)
assert isinstance(a,dict) and isinstance(b,dict)
base['days']=[len(a),len(b)];base['date_keys_equal']=set(a)==set(b)
if not base['date_keys_equal']:print(json.dumps(dict(base,status='INDEX_MISMATCH')));raise SystemExit(0)
set_days=amount_days=weight_days=cash_days=0;max_amount=max_weight=max_cash=0.;first=None
for day in sorted(a):
 x,y=a[day],b[day]
 for obj in [x,y]:
  assert all(callable(getattr(obj,m,None)) for m in ['get_stock_list','get_stock_amount','get_stock_weight','get_cash'])
 sx,sy=set(x.get_stock_list()),set(y.get_stock_list());delta_set=sx!=sy;set_days+=int(delta_set)
 amount=max([abs(float(x.get_stock_amount(k))-float(y.get_stock_amount(k))) for k in sx|sy] or [0.])
 weight=max([abs(float(x.get_stock_weight(k) if k in sx else 0)-float(y.get_stock_weight(k) if k in sy else 0)) for k in sx|sy] or [0.])
 cash=abs(float(x.get_cash())-float(y.get_cash()));amount_days+=int(amount!=0);weight_days+=int(weight!=0);cash_days+=int(cash!=0);max_amount=max(max_amount,amount);max_weight=max(max_weight,weight);max_cash=max(max_cash,cash)
 if first is None and (delta_set or amount or weight or cash):first=str(day)
source=Path(inspect.getfile(type(next(iter(a.values())))))
base.update(status='COMPLETE',holding_set_different_days=set_days,amount_different_days=amount_days,weight_different_days=weight_days,cash_different_days=cash_days,max_amount_diff=max_amount,max_weight_diff=max_weight,max_cash_diff=max_cash,first_different_day=first,accessor_source=str(source),accessor_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),limitation='End-of-day holdings/outcomes, not submitted order intents or unique cause of prediction changes')
print(json.dumps(base,sort_keys=True,allow_nan=False))

READ_ONLY_PY
