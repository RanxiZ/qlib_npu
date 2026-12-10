"""Identify actual stock-rank changes using existing predictions only."""
from pathlib import Path
import argparse,json
import pandas as pd
parser=argparse.ArgumentParser()
for k in ('left','right','labels','dates'):parser.add_argument(k,type=Path)
args=parser.parse_args()
def series(p):
    v=pd.read_pickle(p);s=v.iloc[:,0] if isinstance(v,pd.DataFrame) else v
    assert s.index.is_unique
    return s
a,b,y=map(series,(args.left,args.right,args.labels))
for other in (b,y):assert len(a)==len(other) and a.index.isin(other.index).all()
f=pd.concat([a.rename('a'),b.rename('b'),y.rename('y')],axis=1)
for d in json.loads(args.dates.read_text()):
    day=f.xs(pd.Timestamp(d),level='datetime')
    assert day[['a','b']].notna().all().all()
    data=day.dropna();r=data.rank();z=(r-r.mean())/r.std()
    terms=(z.a-z.b)*z.y/(len(z)-1)
    delta=r.a.corr(r.y)-r.b.corr(r.y);assert abs(terms.sum()-delta)<1e-14
    ids=r.index[r.a!=r.b]
    print(json.dumps(dict(day=d,delta=delta,stocks=[dict(stock=str(i),a=float(data.a[i]),b=float(data.b[i]),left_rank=r.a[i],right_rank=r.b[i],label_rank=r.y[i],daily_contribution=terms[i]) for i in ids],other_normalization_contribution=terms.drop(ids).sum())))
