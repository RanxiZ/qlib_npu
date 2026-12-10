"""Compare one settled ALSTM candidate against frozen A100 protocol B."""
import json
from decimal import Decimal
from pathlib import Path
import sys
row=json.loads(Path(sys.argv[1]).read_text())
base=json.loads(Path(sys.argv[2]).read_text())['metrics']
metrics=row['metrics']
assert set(base)==set(metrics) and len(metrics)==22
groups={'signal':[],'backtest':[],'benchmark':[],'trade':[]}
raw={}
for k,v in metrics.items():
    a=Decimal(base[k]['a100']); n=Decimal(v)
    group='signal' if not k.startswith('1day.') else 'backtest' if 'excess_return' in k else 'benchmark' if 'benchmark' in k else 'trade'
    groups[group].append(k)
    raw[k]=dict(a100=str(a),npu=str(n),npu_minus_a100=str(n-a),gap6=str(max(Decimal(0),abs(n-round(a,6))-Decimal('0.0000005'))),passed=[round(a,d)==round(n,d) for d in (6,7,8)],baseline=base[k]['npu'])
groups.update(model=groups['signal']+groups['backtest'],overall=list(metrics))
counts={g:[sum(raw[k]['passed'][i] for k in keys) for i in range(3)] for g,keys in groups.items()}
print(json.dumps(dict(run=row,metrics=raw,counts=counts,seconds_ratio=row['seconds']/348.340),indent=2))
