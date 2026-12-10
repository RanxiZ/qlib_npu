"""Signed differences across the two rank-changing stocks on each date."""
import json
from pathlib import Path
rows=json.loads(Path('runs/pair_rows.json').read_text())
result=[]
for day in sorted({x['day'] for x in rows}):
    a,b=sorted([r for r in rows if r['day']==day],key=lambda x:x['stock'])
    gaps={k:a[k]-b[k] for k in ('C','D')}
    terms={k:a['terms'][k]-b['terms'][k] for k in a['terms']}
    residual=gaps['C']-gaps['D']-sum(terms.values())
    assert abs(residual)<1e-14
    result.append(dict(day=day,pair=[a['stock'],b['stock']],gaps=gaps,terms=terms,closure=residual))
Path('runs/pair_margins.json').write_text(json.dumps(result,indent=2)+'\n')
for r in result: print(r['day'][:10],r['pair'],r['gaps'],max(r['terms'],key=lambda k:abs(r['terms'][k])))
