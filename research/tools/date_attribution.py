"""Exact symmetric additive decomposition on a common, ordered daily series."""
from pathlib import Path
import json, hashlib, math, statistics as st
root=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text())
data=load(root/'../alstm/runs/rank_abcd.json'); dates=[v[0] for v in load(root/'runs/candidate_daily.json')]
expected=json.loads((root/'../alstm/runs/rank_a100.log').read_text().splitlines()[0].split(' ',1)[1])[0]
assert len(set(dates))==len(dates)==871 and hashlib.sha256('\n'.join(dates).encode()).hexdigest()==expected
result={}; membership={d:[] for d in dates}
for pair in ('AB','CD','BD'):
    x,y=[data['days'][k] for k in pair];n=len(x);assert n==len(y)==len(dates)
    m,l=st.mean(x),st.mean(y);s,t=st.stdev(x),st.stdev(y);rows=[]
    for date,a,b in zip(dates,x,y):
        if a==b:continue
        membership[date].append(pair)
        dm=(a-b)/n;ds=(a-b)*((a-m)+(b-l))/((n-1)*(s+t))
        im=dm*(1/s+1/t)/2;iv=-ds*(m+l)/(2*s*t)
        rows.append(dict(date=date,left=a,right=b,mean=dm,sd=ds,ir_mean=im,ir_sd=iv,ir=im+iv))
    totals={k:math.fsum(r[k] for r in rows) for k in ('mean','sd','ir_mean','ir_sd','ir')}
    for k,value in [('mean',m-l),('sd',s-t),('ir',m/s-l/t)]:assert abs(totals[k]-value)<3e-15
    result[pair]=dict(totals=totals,days=sorted(rows,key=lambda r:-abs(r['ir'])))
groups={}
for date,keys in membership.items():
    if keys:groups.setdefault('+'.join(keys),[]).append(date)
result['exclusive_sets']=groups
(root/'runs/date_attribution.json').write_text(json.dumps(result,indent=2)+'\n')
for k in ('AB','CD','BD'):
    r=result[k]; print(k,r['totals'],[(d['date'],round(d['ir']*1e6,4)) for d in r['days'][:5]],'pos/neg',[sum(d['ir'] for d in r['days'] if d['ir']*v>0) for v in (1,-1)])
print({k:len(v) for k,v in groups.items()})
