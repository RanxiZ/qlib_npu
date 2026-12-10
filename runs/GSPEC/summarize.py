from pathlib import Path
import json
from decimal import Decimal as D, getcontext
getcontext().prec=50
p=Path(__file__).resolve().parent
def read(f): return json.loads((p/f).read_text())
def receipt(f,recorder):
    row,=[json.loads(l[7:]) for l in (p/f).read_text().splitlines() if l.startswith('RESULT ')]
    assert row['recorder']==recorder and row['rows']==261207 and row['days']==871
    return row['metrics']
ref=read('../NativeQualification/reference.json')
prod=read('../JointProjection/result.json')
a,d=ref['metrics'],prod['metrics']
c=receipt('c.log',prod['recorder'])
b=receipt('b.log',ref['recorder']) if (p/'b.log').exists() else {}
assert set(a)==set(d)&set(c) and (not b or set(a)==set(b))
rows={}
for k in a:
    x,z,w=map(D,(a[k],c[k],d[k])); total=x-w
    row=dict(A=a[k],B=b.get(k),C=c[k],D=d[k],total=str(total),A_minus_C=str(x-z))
    components={'C-D':z-w}
    if b:
        y=D(b[k]); components.update({'A-B':x-y,'B-C':y-z})
        assert sum(components.values())==total
        row['cancellation_absolute']=str(sum(map(abs,components.values()))-abs(total))
    row['components']={s:{'signed':str(v),'abs':str(abs(v)),'signed_ratio':str(v/total) if total else None} for s,v in components.items()}
    rows[k]=row
(p/'components.json').write_text(json.dumps(rows,indent=2)+'\n')
