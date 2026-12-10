import json
from decimal import Decimal as D, ROUND_HALF_EVEN
from pathlib import Path
p=Path(__file__).resolve().parent
load=lambda f:json.loads(f.read_text())
ref=load(p.parent/'native_seed_20261123/frozen_reference.json')['metrics']
base=load(p.parents[2]/'alstm/runs/npu_formal/run10/result.json')['metrics']
c=load(p/'receipt.json')
d=load(p.parent/'MSPEC-07/receipt.json')
assert c['checkpoint']==d['checkpoint'] and c['fingerprint']==d['fingerprint']
assert c['rows']==261207 and c['tail']==5207 and len(c['daily']['data'])==871
arms=dict(A=base,B=load(p.parent/'MSPEC-06/full_receipt.json')['metrics'],C=c['metrics'],D={k:v[-1] for k,v in d['series'].items()})
assert len(ref)==22 and all(set(x)==set(ref) for x in arms.values())
groups=load(p.parents[1]/'acceptance.json')['groups'];groups.update(all=list(ref),model=groups['signal']+groups['model_backtest'])
def round_to(x,n):return x.quantize(D(1).scaleb(-n),rounding=ROUND_HALF_EVEN)
q=D('.0000005')
rows={}
for k,raw in ref.items():
    y=D(raw); a,b,c0,d0=(D(arms[z][k]) for z in 'ABCD')
    eff=[b-a,d0-c0,c0-a,d0-b,d0-c0-b+a]
    assert eff[0]+eff[2]+eff[4]==d0-a and eff[3]-eff[2]==eff[4]
    rows[k]=dict(A0=raw,effects=list(map(str,eff)),arms={tag:dict(raw=str(x),signed=str(x-y),absolute=str(abs(x-y)),relative=str(abs((x-y)/y)) if y else None,distance6=str(max(D(0),abs(x-round_to(y,6))-q)),passed=[n for n in range(4,9) if round_to(x,n)==round_to(y,n)]) for tag,x in zip('ABCD',[a,b,c0,d0])})
counts={arm:{g:[sum(n in rows[k]['arms'][arm]['passed'] for k in ks) for n in range(4,9)] for g,ks in groups.items()} for arm in arms}
changes={}
for left,right in ('AB','CD','AC','BD'):
    changes[left+right]={}
    for n in range(4,9):
        added=[k for k in rows if n not in rows[k]['arms'][left]['passed'] and n in rows[k]['arms'][right]['passed']]
        lost=[k for k in rows if n in rows[k]['arms'][left]['passed'] and n not in rows[k]['arms'][right]['passed']]
        changes[left+right][n]=dict(added=added,lost=lost,net=len(added)-len(lost))
(p/'scores.json').write_text(json.dumps(dict(columns=['B-A','D-C','C-A','D-B','interaction'],counts=counts,changes=changes,metrics=rows),indent=2)+'\n')
print({k:v['all'] for k,v in counts.items()})
print(changes)
for k,r in rows.items():print(k,*[format(D(x),'.5g') for x in r['effects']],r['arms']['C']['raw'])
