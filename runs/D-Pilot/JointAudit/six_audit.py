from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean
from math import sqrt
def correlation(a,b):
    u,v=mean(a),mean(b)
    return sum((x-u)*(y-v) for x,y in zip(a,b))/sqrt(sum((x-u)**2 for x in a)*sum((y-v)**2 for y in b))
import json

root=Path(__file__).resolve().parent
load=lambda p:json.loads((root/p).read_text())
labels=load('labels_six_days.json')
daily=load('daily_attribution.json')
def ranks(values):
    groups={}
    for i,x in enumerate(values): groups.setdefault(x,[]).append(i)
    out=[0]*len(values); start=1
    for x,g in sorted(groups.items()):
        for i in g: out[i]=2*start+len(g)-1
        start+=len(g)
    return out

rows={}
for line in (root/'a100_six_days.txt').read_text().splitlines():
    if line.startswith(('C ','pilot ')):
        key,day,data=line.split(' ',2); rows[key,day]=json.loads(data)
result=[]
for line in (root/'hidelab_six_days.jsonl').read_text().splitlines():
    key,day,s=json.loads(line); ids=sorted(s); digest,a,near=rows[key,day]
    assert day in daily[key]['top3'] and len(ids)==len(a) and sha256('\n'.join(ids).encode()).hexdigest()==digest
    n=ranks([s[k] for k in ids]); lab=labels[day]; ix=[i for i,k in enumerate(ids) if k in lab]
    def ric(v): return correlation(ranks([v[i] for i in ix]),[lab[ids[i]] for i in ix])
    b,d=ric(a),ric(n)
    expected=daily[key]['days'][day]
    assert max(abs(b-expected['B']),abs(d-expected['D']))<1e-14
    pairs=[]
    for i,j in combinations(range(len(ids)),2):
        sign=lambda x:(x>0)-(x<0)
        if sign(a[i]-a[j])==sign(n[i]-n[j]): continue
        x,y=ids[i],ids[j]
        diff=next((g if q==x else -g for p,q,g in near if {p,q}=={x,y}),None)
        pairs.append(dict(x=x,y=y,a_gap=diff,n_gap=s[x]-s[y],ranks=[[a[i]/2,a[j]/2],[n[i]/2,n[j]/2]],labels=[lab.get(x),lab.get(y)]))
    result.append(dict(key=key,day=day,n=len(ix),delta=b-d,pairs=pairs))
    print(key,day,b-d,pairs)
assert len(result)==len(rows)==6
(root/'six_verified.json').write_text(json.dumps(result,indent=2)+'\n')
