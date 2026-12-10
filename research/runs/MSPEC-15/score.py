from decimal import Decimal as D,ROUND_HALF_EVEN
from pathlib import Path
import json
p=Path(__file__).resolve().parent
load=lambda f:json.loads(f.read_text())
ref=load(p.parent/'native_seed_20261123/frozen_reference.json')['metrics']
base={k:v[-1] for k,v in load(p.parent/'MSPEC-07/receipt.json')['series'].items()}
r=load(p/'receipt.json')
groups=load(p.parents[1]/'acceptance.json')['groups']
groups.update(model=groups['signal']+groups['model_backtest'],all=list(ref))
assert set(ref)==set(base)==set(r["metrics"]) and len(ref)==22
out={}
for k,y in ref.items():
    x,z,y=map(D,(r['metrics'][k],base[k],y))
    digits={}
    for n in range(4,9):
        q=D(1).scaleb(-n)
        rounded=lambda v:v.quantize(q,rounding=ROUND_HALF_EVEN)
        digits[n]=[rounded(x)==rounded(y),rounded(z)==rounded(y)]
        if n==6: distance=max(D(0),abs(x-rounded(y))-q/2)
    q4=D('.0001'); target4=y.quantize(q4,rounding=ROUND_HALF_EVEN)
    signed_margin=q4/2-abs(x-target4)
    out[k]=dict(distance4=str(max(D(0),-signed_margin)),headroom4=str(signed_margin) if digits[4][0] else None,baseline_distance4=str(max(D(0),abs(z-target4)-q4/2)),reference=str(y),native=str(z),candidate=str(x),candidate_minus_native=str(x-z),native_signed=str(z-y),native_absolute=str(abs(z-y)),native_relative=str(abs((z-y)/y)) if y else None,native_distance6=str(max(D(0),abs(z-y.quantize(D(".000001"),rounding=ROUND_HALF_EVEN))-D(".0000005"))),signed=str(x-y),absolute=str(abs(x-y)),relative=str(abs((x-y)/y)) if y else None,distance6=str(distance),error_change=str(abs(x-y)-abs(z-y)),digits=digits)
counts={g:[sum(out[k]['digits'][n][0] for k in keys) for n in range(4,9)] for g,keys in groups.items()}
changes={n:{name:[k for k in ref if out[k]['digits'][n]==v] for name,v in [('added',[True,False]),('lost',[False,True])]} for n in range(4,9)}
baseline_counts={g:[sum(out[k]["digits"][n][1] for k in keys) for n in range(4,9)] for g,keys in groups.items()}
for row in changes.values():row["net"]=len(row["added"])-len(row["lost"])
(p/'full_scores.json').write_text(json.dumps(dict(counts=counts,baseline_counts=baseline_counts,changes=changes,metrics=out),indent=2))
print(counts,changes)
for g in ['signal','model_backtest']:
 print(g,[(k,out[k]['error_change']) for k in groups[g]])
