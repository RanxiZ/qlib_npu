from decimal import Decimal as D,ROUND_HALF_EVEN
from pathlib import Path
import json
p=Path(__file__).resolve().parent
load=lambda f:json.loads(f.read_text())
ref=load(p.parent/'native_seed_20261123/frozen_reference.json')['metrics']
base=load(p.parents[2]/'alstm/runs/npu_formal/run10/result.json')['metrics']
r=load(p/'receipt.json')
groups=load(p.parents[1]/'acceptance.json')['groups']
groups.update(model=groups['signal']+groups['model_backtest'],all=list(ref))
out={}
for k,y in ref.items():
    x,z,y=map(D,(r['series'][k][-1],base[k],y))
    digits={}
    for n in range(4,9):
        q=D(1).scaleb(-n)
        rounded=lambda v:v.quantize(q,rounding=ROUND_HALF_EVEN)
        digits[n]=[rounded(x)==rounded(y),rounded(z)==rounded(y)]
        if n==6: distance=max(D(0),abs(x-rounded(y))-q/2)
    out[k]=dict(reference=str(y),native=str(z),fused=str(x),signed=str(x-y),absolute=str(abs(x-y)),relative=str(abs((x-y)/y)) if y else None,distance6=str(distance),error_change=str(abs(x-y)-abs(z-y)),digits=digits)
counts={g:[sum(out[k]['digits'][n][0] for k in keys) for n in range(4,9)] for g,keys in groups.items()}
changes={n:{name:[k for k in ref if out[k]['digits'][n]==v] for name,v in [('added',[True,False]),('lost',[False,True])]} for n in range(4,9)}
(p/'scores.json').write_text(json.dumps(dict(counts=counts,changes=changes,metrics=out),indent=2))
print(counts,changes)
for g in ['signal','model_backtest']:
 print(g,[(k,out[k]['error_change']) for k in groups[g]])
