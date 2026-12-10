"""Read A100 text summary, validate binary64 series and attribute paired daily changes."""
import hashlib, json, struct, sys
from math import fsum, isclose
from pathlib import Path
from statistics import mean, stdev

root=Path(__file__).resolve().parents[2]
out=root/'gru_phase2/runs/D-Pilot/JointAudit'
series=json.loads((out/'hidelab_days.json').read_text())
dates=series['dates']
raw=(root/'gru/runs/GRU_PROTOCOL_C/a100_daily.f64le').read_bytes()
def sha(raw): return hashlib.sha256(raw).hexdigest()
assert sha(raw)=="fe6fc8702957ede5a2b597e92d936edbf297e73124d4e0c5dadaa7c35652b53d" and len(raw)==871*16
baseline=[r for _,r in struct.iter_unpack('<dd',raw)]
lines=Path(sys.argv[1]).read_text().splitlines()
assert 'dates '+sha('\n'.join(dates).encode()) in lines
result={}
for key in ('C','pilot'):
    line,=[s for s in lines if s.startswith(key+' ')]
    _,digest,edits=line.split(' ',2)
    b=baseline.copy(); d=series[key]
    for i,x in json.loads(edits): b[i]=x
    assert sha(struct.pack('<871d',*b))==digest
    u,v=mean(b),mean(d); s,t=stdev(b),stdev(d)
    rows={}
    for day,x,y in zip(dates,b,d):
        if x==y: continue
        dm=(x-y)/len(b)
        ds=(x-y)*(x+y-u-v)/((len(b)-1)*(s+t))
        rows[day]=dict(B=x,D=y,mean=dm,sd=ds,ratio_mean=dm*(1/s+1/t)/2,ratio_sd=-ds*(u+v)/(2*s*t))
    for k,total in [('mean',u-v),('sd',s-t)]:
        assert isclose(fsum(a[k] for a in rows.values()),total,abs_tol=1e-16)
    result[key]=dict(days=rows,top3=sorted(rows,key=lambda day:(-abs(rows[day]['sd']),day))[:3])
(out/'daily_attribution.json').write_text(json.dumps(result,indent=2)+'\n')
