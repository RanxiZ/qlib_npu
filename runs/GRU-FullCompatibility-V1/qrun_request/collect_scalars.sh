#!/bin/bash
# Read-only scalar/metadata export after the single approved job. No model unpickling.
set -euo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 openlibing-DevEnv-446572 'cd /workspace/gru_alignment/fullcompat_v1_qrun_20261202 && /usr/local/python3.12.13/bin/python3.12 -' <<'PY'
from pathlib import Path
import hashlib,json
import pandas as pd
root=Path('/workspace/gru_alignment/fullcompat_v1_qrun_20261202')
records=[p for p in (root/'mlruns').glob('*/*') if (p/'meta.yaml').is_file() and (p/'metrics').is_dir()]
assert len(records)==1,[str(p) for p in records]
p=records[0];wanted=['IC','ICIR','Rank IC','Rank ICIR']+[f'1day.excess_return_{cost}.{metric}' for cost in ['with_cost','without_cost'] for metric in ['mean','std','annualized_return','information_ratio','max_drawdown']]
metrics={}
for name in wanted:
 f=p/'metrics'/name
 if f.exists():
  rows=[x.split() for x in f.read_text().splitlines() if x.strip()]
  metrics[name]=rows[-1][1]
metadata={'recorder':p.name,'recorder_path':str(p),'meta_yaml':(p/'meta.yaml').read_text(),'metrics':metrics,'entry_sha256':hashlib.sha256((root/'run.py').read_bytes()).hexdigest(),'artifacts':{}}
for f in sorted((p/'artifacts').rglob('*')):
 if f.is_file():metadata['artifacts'][str(f.relative_to(p/'artifacts'))]={'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
f=p/'artifacts/pred.pkl'
if f.exists():
 pred=pd.read_pickle(f);metadata['prediction']={'rows':len(pred),'columns':[str(x) for x in pred.columns] if hasattr(pred,'columns') else None,'days':len(pred.index.get_level_values('datetime').unique()),'dtype':str(pred.dtypes)}
reports=list((p/'artifacts').glob('portfolio_analysis/report_normal_1day.pkl'))
if reports:
 report=pd.read_pickle(reports[0]);metadata['backtest']={'rows':len(report),'trading_days':len(report.index.unique()),'first_date':str(report.index.min()),'last_date':str(report.index.max())}
print(json.dumps(metadata,allow_nan=False,sort_keys=True))
PY
