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
others={'mspec16':{k:v['candidate'] for k,v in load(p.parent/'MSPEC-16/scores.json')['metrics'].items()},'mspec07':{k:v['candidate'] for k,v in load(p.parent/'MSPEC-07/scores.json')['metrics'].items()},'mspec09':{k:v['candidate'] for k,v in load(p.parent/'MSPEC-09/scores.json')['metrics'].items()},'mspec15':{k:v['candidate'] for k,v in load(p.parent/'MSPEC-15/full_scores.json')['metrics'].items()},'fixed_weight':load(p.parent/'MSPEC-06/full_receipt.json')['metrics'],'tspec02':{k:v['fused'] for k,v in load(p.parent/'TSPEC-02/scores.json')['metrics'].items()}}
assert set(ref)==set(base)==set(r['series']) and len(ref)==22
out={}
for k,y in ref.items():
    x,z,y=map(D,(r['series'][k][-1],base[k],y))
    digits={}
    for n in range(4,9):
        q=D(1).scaleb(-n)
        rounded=lambda v,n=n:v.quantize(D(1).scaleb(-n),rounding=ROUND_HALF_EVEN)
        digits[n]=[rounded(x)==rounded(y),rounded(z)==rounded(y)]
        if n==6: distance=max(D(0),abs(x-rounded(y))-q/2)
    q4=D('.0001'); center=y.quantize(q4,rounding=ROUND_HALF_EVEN)
    out[k]=dict(target4=[str(center-q4/2),str(center+q4/2)],distance4=str(max(D(0),abs(x-center)-q4/2)),margin4=str(q4/2-abs(x-center)) if digits[4][0] else None,reference=str(y),native=str(z),candidate=str(x),signed=str(x-y),absolute=str(abs(x-y)),relative=str(abs((x-y)/y)) if y else None,distance6=str(distance),error_change=str(abs(x-y)-abs(z-y)),digits=digits)
counts={g:[sum(out[k]['digits'][n][0] for k in keys) for n in range(4,9)] for g,keys in groups.items()}
changes={n:{name:[k for k in ref if out[k]['digits'][n]==v] for name,v in [('added',[True,False]),('lost',[False,True])]} for n in range(4,9)}
baseline_counts={g:[sum(out[k]['digits'][n][1] for k in keys) for n in range(4,9)] for g,keys in groups.items()}
for v in changes.values(): v['net']=len(v['added'])-len(v['lost'])
print(counts,changes)
comparisons={}
changes_by_baseline={}
for name, vals in {'run10':base,**others}.items():
    assert set(vals)==set(ref)
    comparisons[name]={g:[sum(rounded(D(vals[k]),n)==rounded(D(ref[k]),n) for k in keys) for n in range(4,9)] for g,keys in groups.items()}
    changes_by_baseline[name]={}
    for n in range(4,9):
        added=[k for k in ref if out[k]['digits'][n][0] and rounded(D(vals[k]),n)!=rounded(D(ref[k]),n)]
        lost=[k for k in ref if not out[k]['digits'][n][0] and rounded(D(vals[k]),n)==rounded(D(ref[k]),n)]
        changes_by_baseline[name][n]=dict(added=added,lost=lost,net=len(added)-len(lost))
    for k,v in vals.items():
        y=D(ref[k]); z=D(v); q=D('.000001')
        out[k][name]=dict(raw=v,signed=str(z-y),absolute=str(abs(z-y)),relative=str(abs((z-y)/y)) if y else None,distance4=str(max(D(0),abs(z-y.quantize(D('.0001'),rounding=ROUND_HALF_EVEN))-D('.00005'))),distance6=str(max(D(0),abs(z-y.quantize(q,rounding=ROUND_HALF_EVEN))-q/2)))
(p/'scores.json').write_text(json.dumps(dict(counts=counts,comparisons=comparisons,changes_by_baseline=changes_by_baseline,changes=changes,metrics=out),indent=2))
for g in ['signal','model_backtest']:
 print(g,[(k,out[k]['error_change']) for k in groups[g]])
