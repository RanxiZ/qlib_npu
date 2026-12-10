"""Read completed local-to-device recorders without replaying training or backtest."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

run, = Path('mlruns').glob('*/*/artifacts')
old, = Path('/workspace/gru_alignment/joint_formal_w37tGr').glob('mlruns/*/11c5b697a0654e8e8d0dd86b8faada27/artifacts')
a,b = [pd.read_pickle(p/'pred.pkl').iloc[:,0] for p in (old,run)]
assert a.index.equals(b.index) and len(b)==261207
diff = b.astype(float)-a
daily = pd.DataFrame(index=a.index)
for tag,values in [('old',a),('new',b)]:
    daily[tag]=values.groupby(level='datetime').rank()
    daily[tag+'_top']=values.sort_index().groupby(level='datetime').rank(method='first',ascending=False)<=50
days=pd.DataFrame({'ranks':(daily.old!=daily.new).groupby(level='datetime').sum(),'top_members':(daily.old_top!=daily.new_top).groupby(level='datetime').sum()})
assert len(days)==871
def orders(ind,date,keys):
    entry=ind.order_indicator_his[date]
    return pd.DataFrame({k:pd.Series(entry.data[k].data,index=entry.data[k].index.tolist()) for k in keys}).sort_index()
pos1,pos2=[pd.read_pickle(p/'portfolio_analysis/positions_normal_1day.pkl') for p in (old,run)]
i1,i2=[pd.read_pickle(p/'portfolio_analysis/indicators_normal_1day_obj.pkl') for p in (old,run)]
days['holdings']=[set(pos1[d].get_stock_list())!=set(pos2[d].get_stock_list()) for d in days.index]
for col,keys in [('orders',['amount','trade_dir']),('fills',['deal_amount','trade_dir','trade_price'])]:
    days[col]=[not orders(i1,d,keys).equals(orders(i2,d,keys)) for d in days.index]
days.to_csv('daily.csv')
metrics={}
for f in (run.parent/'metrics').rglob('*'):
    if f.is_file():
        metrics[f.name]=f.read_text().splitlines()[-1].split()[1]
print(json.dumps(dict(recorder=run.parent.name,metrics=metrics,changed_days=(days!=0).sum().to_dict(),changed_rank_rows=int(days.ranks.sum()),prediction_changed=int((diff!=0).sum()),prediction_rms=float(np.sqrt((diff**2).mean())),prediction_max=float(diff.abs().max()))))
