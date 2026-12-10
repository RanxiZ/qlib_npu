from pathlib import Path
from decimal import Decimal as D, ROUND_HALF_EVEN
import sys,json
root=Path(__file__).resolve().parents[2]
d=root/'gru_phase2/runs/D-Pilot'
a,n=[json.loads((d/f'{s}.json').read_text()) for s in ('a100','npu')]
refs=root/'gru/runs/GRU_PROTOCOL_C'
oa=json.loads((refs/'a100_five.json').read_text())['runs'];on=list(map(json.loads,(refs/'npu_all.jsonl').read_text().splitlines()))
assert all(row['metrics']==oa[0]['metrics'] for row in oa) and all(row['metrics']==on[0]['metrics'] for row in on)
rows={}
for label,left,right in [('A',a,n),('B',a,oa[0]),('C',n,on[0]),('D',n,oa[0]),('E',oa[0],on[0])]:
    assert len(left['metrics'])==14 and left['metrics'].keys()==right['metrics'].keys()
    out={}
    for k,x in left['metrics'].items():
        x,y=D(x),D(right['metrics'][k]);checks=[]
        for digits in (6,7,8):
            u=D(1).scaleb(-digits);z=y.quantize(u,rounding=ROUND_HALF_EVEN);checks.append([x.quantize(u,rounding=ROUND_HALF_EVEN)==z,str(max(0,abs(x-z)-u/2))])
        out[k]=dict(left=str(x),right=str(y),difference=str(x-y),checks=checks)
    rows[label]=dict(counts=[sum(m['checks'][j][0] for m in out.values()) for j in range(3)],metrics=out)
(d/'comparisons.json').write_text(json.dumps(rows,indent=2))
