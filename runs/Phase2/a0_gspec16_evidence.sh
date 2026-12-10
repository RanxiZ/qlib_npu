(
set -eu
python3 - <<'PY'
import hashlib, json, pandas as pd
from pathlib import Path
rid='b4d9ae54eb4143b99a5f6449f3f05260'
p,=Path('/tmp/gru_a100_five_135o7yej/run_1').glob(f'mlruns/*/{rid}/artifacts')
f=p/'portfolio_analysis'
r,h,o=(pd.read_pickle(f/n) for n in ('report_normal_1day.pkl','positions_normal_1day.pkl','indicators_normal_1day_obj.pkl'))
pred=pd.read_pickle(p/'pred.pkl').iloc[:,0]
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
dig=lambda x:sha(json.dumps(x,sort_keys=True,separators=(',',':')))
days=r.index.strftime('%Y-%m-%d').tolist(); cal=sha('\n'.join(days))
assert len(r)==871 and r.index.is_unique and r.index.is_monotonic_increasing
assert cal=='7365fc79fdf066d47b59f1f07751f80b4fb642c3bc9116892b8a78bb828cfc3a'
assert len(pred)==261207 and pred.index.is_unique and set(h)==set(r.index)
g=r['return']-r['bench']; assert abs(g.mean()-0.00034662210290025195)<1e-15
v=pd.DataFrame({'gross':g,'net':g-r['cost'],'cost':r['cost']})
print('GRU_EVIDENCE_BEGIN')
print('IDENTITY',rid,'archived native cuDNN prediction',cal,dig([float(x).hex() for x in r['bench']]))
m,t=[],[]
for d in r.index:
    m.append(sorted(h[d].get_stock_list()))
    q=o.order_indicator_his[d].data
    z=pd.DataFrame({k:pd.Series(q[k].data,index=q[k].index.tolist()) for k in ('trade_dir','deal_amount')}).sort_index()
    t.append([[str(s),int(a.trade_dir),bool(abs(a.deal_amount)>0)] for s,a in z.iterrows() if pd.notna(a.trade_dir)])
for i in range(0,len(r),64):
    j=min(i+64,len(r)); b=v.iloc[i:j]
    print('BLOCK',json.dumps(dict(first=days[i],last=days[j-1],n=j-i,members=dig(m[i:j]),orders=dig(t[i:j]),sums=b.sum().to_dict(),squares=(b[['gross','net']]**2).sum().to_dict())))
i=days.index('2019-02-14'); scores=pred.xs(r.index[i-1],level='datetime').sort_values(ascending=False)
print('WITNESS',days[i],days[i-1],dig(m[i-1]),dig(m[i]),json.dumps([a for a in t[i] if a[2]]),json.dumps({s:[int(scores.index.get_loc(s))+1,float(scores[s])] for s in ('SZ000876','SZ300142') if s in scores}))
print('GRU_EVIDENCE_END')
PY
)
