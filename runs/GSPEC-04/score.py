from pathlib import Path
import json
from decimal import Decimal as D, ROUND_HALF_EVEN
r=Path(__file__).resolve().parent
def load(name):return json.loads((r/name).read_text())
ref=load('../NativeQualification/reference.json')['metrics']
arms=dict(A=load('../JointProjection/result.json')['metrics'],
          B={k:v['mixed'] for k,v in load('../GSPEC-02/mixed_scores.json')['metrics'].items()},
          C=next(json.loads(l[8:]) for l in (r/'c.log').read_text().splitlines() if l.startswith('metrics ')),
          D=load('../GSPEC-03/result.json')['metrics'])
counts={k:[[0]*5 for _ in range(3)] for k in arms}
rows={}
for k,raw in ref.items():
    ref_val=D(raw); q=D('.000001')
    row={}
    for arm,values in arms.items():
        x=D(values[k]); delta=x-ref_val
        passing=[x.quantize(u,rounding=ROUND_HALF_EVEN)==ref_val.quantize(u,rounding=ROUND_HALF_EVEN) for u in (D(1).scaleb(-i) for i in range(4,9))]
        for i,ok in enumerate(passing):
            counts[arm][0][i]+=ok
            counts[arm][1+int(k.startswith('1day.'))][i]+=ok
        row[arm]=dict(raw=str(x),signed=str(delta),absolute=str(abs(delta)),relative=str(abs(delta/ref_val)),distance6=str(max(D(0),abs(x-ref_val.quantize(q,rounding=ROUND_HALF_EVEN))-q/2)),pass_4_to_8=passing)
    a,b,c,d=[D(row[arm]['raw']) for arm in arms]
    assert b-a+d-b==c-a+d-c==d-a
    components=dict(B_minus_A=b-a,D_minus_C=d-c,C_minus_A=c-a,D_minus_B=d-b,interaction=d-c-b+a)
    rows[k]=dict(reference=raw,arms=row,components={key:str(value) for key,value in components.items()},cancellation={ 'via_B':str(abs(b-a)+abs(d-b)-abs(d-a)), 'via_C':str(abs(c-a)+abs(d-c)-abs(d-a))})
(r/'scores.json').write_text(json.dumps(dict(counts=counts,metrics=rows),indent=2)+'\n')
print(counts)
for k in ('IC','ICIR','Rank IC','Rank ICIR','1day.excess_return_with_cost.std','1day.excess_return_without_cost.std'):
    print(k,rows[k]['components'],[v['distance6'] for v in rows[k]['arms'].values()])
