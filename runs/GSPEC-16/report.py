# coding: utf-8
from pathlib import Path
import json,re
from decimal import Decimal as D,ROUND_HALF_EVEN
r=Path(__file__).resolve().parent
def load(p): return json.loads((r/p).read_text())
f=load('result.json'); refs=load('../NativeQualification/reference.json')['metrics']
old=load('../GSPEC-03/result.json')['metrics']
fixed=load('../GSPEC-02/mixed_scores.json')['metrics']
assert set(refs)<=set(f['metrics'])
log=(r/'formal.log').read_text()
seconds,peak=re.search(r'^COMPLETE ([\d.]+) (\d+)',log,re.M).groups()
epochs=re.findall(r'train -([\d.]+), valid -([\d.]+)',log)
best=int(re.search(r'best score: .* @ (\d+)',log)[1])
rows={}; counts={}; changes={}
for name,metrics in [('D',old),('fixed',{k:v['mixed'] for k,v in fixed.items()}),('FusedGatesTrainOnly',f['metrics'])]:
    counts[name]=[[0]*5 for _ in range(3)]
    for k,v in refs.items():
        a,b=D(v),D(metrics[k]); diff=b-a
        q=D('.000001')
        row=dict(reference=str(a),value=str(b),signed=str(diff),absolute=str(abs(diff)),relative=str(abs(diff/a)),distance6=str(max(D(0),abs(b-a.quantize(q,rounding=ROUND_HALF_EVEN))-q/2)),distance4=str(max(D(0),abs(b-a.quantize(D('.0001'),rounding=ROUND_HALF_EVEN))-D('.00005'))),passes=[])
        rows.setdefault(k,{})[name]=row
        for i in range(5):
            q=D(1).scaleb(-4-i)
            ok=a.quantize(q,rounding=ROUND_HALF_EVEN)==b.quantize(q,rounding=ROUND_HALF_EVEN)
            row['passes'].append(ok)
            counts[name][0][i]+=ok
            counts[name][1+int(k.startswith('1day.'))][i]+=ok
for prev in ('D','fixed'):
    changes[prev]={str(i+4):{label:[k for k,v in rows.items() if (v[prev]['passes'][i],v['FusedGatesTrainOnly']['passes'][i])==flags] for label,flags in [('added',(False,True)),('lost',(True,False))]} for i in range(5)}
out=dict(counts=counts,changes=changes,metrics=rows,seconds=seconds,peak_bytes=int(peak),best_epoch=best,epochs=epochs)
(r/'scores.json').write_text(json.dumps(out,indent=2)+'\n')
print(counts,changes,seconds,peak,best,len(epochs))
