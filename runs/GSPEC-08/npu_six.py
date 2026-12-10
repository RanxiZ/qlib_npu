import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path('/workspace/gru_alignment')
def recorder(folder,run):
    a,=(root/folder).glob(f'mlruns/*/{run}/artifacts/portfolio_analysis')
    return tuple(pd.read_pickle(a/f) for f in ('report_normal_1day.pkl','positions_normal_1day.pkl','indicators_normal_1day_obj.pkl'))
arms={'A':recorder('joint_formal_w37tGr','11c5b697a0654e8e8d0dd86b8faada27'),
      'B':pd.read_pickle(root/'gspec_mixed_DZdPGz/business.pkl'),
      'C':pd.read_pickle(root/'gspec04_c_6d50014f/business.pkl'),
      'D':recorder('mixed_formal_cebSDd','6d50014fe0b54733ba199def1126b8f5')}
def date(d):return d.strftime('%Y-%m-%d')
def holdings(p):return {k:float(p.get_stock_amount(k)) for k in p.get_stock_list()}
def calls(obj,keys):
    return {d:pd.DataFrame({k:pd.Series(np.asarray(row.data[k].data),index=row.data[k].index.tolist()) for k in keys}).sort_index()
            for d,row in obj.order_indicator_his.items()}
def view(r):
    excess=r['return']-r['bench']
    return pd.DataFrame({'gross':excess,'net':excess-r['cost'],'cost':r['cost']})
days=arms['A'][0].index
assert len(days)==871 and days.is_unique and days.is_monotonic_increasing
for report,pos,_ in arms.values():assert report.index.equals(days) and set(pos)==set(days)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
for arm,(r,pos,obj) in arms.items():
    for text in ('2019-02-13','2019-02-14','2019-02-15','2020-03-02','2020-03-03','2020-03-04'):
        d=pd.Timestamp(text); i=r.index.get_loc(d); assert i>0
        h={s:float(pos[d].get_stock_amount(s)).hex() for s in pos[d].get_stock_list()}
        rec=obj.order_indicator_his[d].data
        frame=pd.DataFrame({k:pd.Series(np.asarray(rec[k].data),index=rec[k].index.tolist()) for k in ('amount','deal_amount','trade_dir','trade_price')}).sort_index()
        def canonical(keys):return [[str(s),*[float(row[k]).hex() for k in keys]] for s,row in frame.iterrows()]
        trades={side:sorted(str(s) for s,row in frame.iterrows() if abs(row.deal_amount)>0 and int(row.trade_dir)==flag) for side,flag in [('buy',1),('sell',0)]}
        gross=float(r.at[d,'return']-r.at[d,'bench']); cost=float(r.at[d,'cost'])
        print('RESULT day',arm,text,json.dumps(dict(signal_day=r.index[i-1].strftime('%Y-%m-%d'),gross=gross,cost=cost,net=gross-cost,members=digest(sorted(h)),quantities=digest(h),orders=digest(canonical(['amount','trade_dir'])),fills=digest(canonical(['deal_amount','trade_dir','trade_price'])),counts=[len(h),len(frame)],trades=trades),allow_nan=False))
