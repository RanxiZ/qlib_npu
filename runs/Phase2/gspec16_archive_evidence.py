"""Read local recorder artifacts and print only bounded, cross-site summaries."""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd

A0 = 'b4d9ae54eb4143b99a5f6449f3f05260'
G16 = 'de447b0b0e1f415989dd434e26eaaba1'
side = sys.argv[1]
assert side in ('A0','G16')
root, recorder, gross_mean = (
    ('/tmp/gru_a100_five_135o7yej/run_1', A0, 0.00034662210290025195)
    if side == 'A0' else
    ('/workspace/gru_alignment/gspec16_trainonly', G16, 0.0003458818897989315)
)
art, = Path(root).glob(f'mlruns/*/{recorder}/artifacts')
pa = art/'portfolio_analysis'
r = pd.read_pickle(pa/'report_normal_1day.pkl')
positions = pd.read_pickle(pa/'positions_normal_1day.pkl')
orders = pd.read_pickle(pa/'indicators_normal_1day_obj.pkl').order_indicator_his
pred = pd.read_pickle(art/'pred.pkl').iloc[:,0]
dates = r.index.strftime('%Y-%m-%d').tolist()
sha = lambda v: hashlib.sha256(v).hexdigest()
def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',',':')).encode())
calendar = sha('\n'.join(dates).encode())
assert len(dates)==871 and r.index.is_unique and r.index.is_monotonic_increasing
assert calendar=='7365fc79fdf066d47b59f1f07751f80b4fb642c3bc9116892b8a78bb828cfc3a'
assert len(pred)==261207 and pred.index.is_unique
assert set(positions)==set(r.index) and set(r.index).issubset(orders)
gross = r['return']-r['bench']
assert abs(gross.mean()-gross_mean)<1e-15
values = pd.DataFrame({'gross':gross,'net':gross-r['cost'],'cost':r['cost']})
def emit(tag, data):
    print(tag, json.dumps(data, separators=(',',':'), allow_nan=False))
print('GRU_EVIDENCE_BEGIN')
emit('IDENTITY', dict(recorder=recorder, side=side, calendar=calendar,
     evidence='archived native cuDNN prediction' if side=='A0' else 'archived GSPEC-16 production prediction',
     predictions=len(pred), days=len(dates), bench_sha=digest([float(x).hex() for x in r['bench']])))
members, trade_keys = [], []
witness = {'2019-02-13','2019-02-14','2019-02-15','2020-03-02','2020-03-03','2020-03-04'}
symbols = ['SZ000876','SZ300142','SZ000100','SZ002001']
for i,d in enumerate(r.index):
    p = positions[d]
    h = sorted(p.get_stock_list())
    members.append(h)
    row = orders[d].data
    order = {k:pd.Series(v.data,index=v.index.tolist()) for k,v in row.items()
             if k in ('amount','trade_dir','deal_amount','trade_price')}
    frame = pd.DataFrame(order).sort_index()
    decisions = [[str(s),int(v.trade_dir),bool(abs(v.deal_amount)>0)] for s,v in frame.iterrows()
                 if pd.notna(v.trade_dir)]
    trade_keys.append(decisions)
    if dates[i] in witness:
        previous = r.index[i-1]
        scores = pred.xs(previous,level='datetime').sort_values(ascending=False)
        selected = {s:[int(scores.index.get_loc(s))+1,float(scores[s])] for s in symbols if s in scores}
        numeric = [[str(s)]+[float(v[k]).hex() for k in ('amount','trade_dir','deal_amount','trade_price')]
                   for s,v in frame.iterrows()]
        emit('WITNESS', dict(day=dates[i], signal_day=dates[i-1],
             prev_members=digest(members[i-1]), members=digest(h),
             quantities=digest({s:float(p.get_stock_amount(s)).hex() for s in h}),
             cash=str(float(p.get_cash())), orders_fills=digest(numeric),
             actual=[a for a in decisions if a[2]], score=selected,
             returns=values.loc[d].to_dict()))
for start in range(0,len(r),64):
    sl = slice(start,start+64)
    block = values.iloc[sl]
    emit('BLOCK', dict(first=dates[start], last=dates[start+len(block)-1], n=len(block),
         members=digest(members[sl]), orders=digest(trade_keys[sl]),
         sums=block.sum().to_dict(), squares=(block[['gross','net']]**2).sum().to_dict()))
print('GRU_EVIDENCE_END')
