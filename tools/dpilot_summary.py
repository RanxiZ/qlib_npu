import json,re,hashlib,pickle,sys
from pathlib import Path
import pandas as pd
root=Path(sys.argv[1]); metrics,=root.glob("mlruns/*/*/metrics")
keys=['IC','ICIR','Rank IC','Rank ICIR']+[f'1day.excess_return_{c}_cost.{k}' for c in ('with','without') for k in ('mean','std','annualized_return','information_ratio','max_drawdown')]
values={k:(metrics/k).read_text().splitlines()[-1].split()[1] for k in keys}
log=(root/'qrun.log').read_text(errors='replace'); a=metrics.parent/'artifacts'
ric=pd.read_pickle(a/'sig_analysis/ric.pkl');assert len(ric)==871
result=dict(metrics=values,recorder=metrics.parent.name,seconds=float((root/'elapsed').read_text()),best=re.findall(r'best score:.*?@\s*(\d+)',log),epochs=len(re.findall(r'Epoch\d+:',log)),rank_mean=float(ric.mean()),rank_sd=float(ric.std()),contention=(root/'contention').exists())
print(json.dumps(result))
