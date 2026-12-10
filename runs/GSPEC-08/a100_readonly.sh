(
set -euo pipefail
echo GRU_GSPEC08_BEGIN
trap 'echo "GRU_GSPEC08_END status=$?"' EXIT
python3 - <<'PY'
import hashlib, inspect, json
from pathlib import Path
import pandas as pd, numpy as np
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
R=Path('/tmp/gru_a100_five_135o7yej')
P,=R.glob('run_1/mlruns/*/b4d9ae54eb4143b99a5f6449f3f05260/artifacts')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((R/'seeded.yaml').read_bytes())=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
cfg=YAML(typ='safe').load(R/'seeded.yaml')
F=P/'portfolio_analysis'
r=pd.read_pickle(F/'report_normal_1day.pkl'); pos=pd.read_pickle(F/'positions_normal_1day.pkl')
obj=pd.read_pickle(F/'indicators_normal_1day_obj.pkl')
assert len(r)==871 and r.index.is_unique and r.index.is_monotonic_increasing
assert sha('\n'.join(r.index.strftime('%Y-%m-%d')).encode())=='7365fc79fdf066d47b59f1f07751f80b4fb642c3bc9116892b8a78bb828cfc3a'
strategy=cfg['port_analysis_config']['strategy']
assert strategy['class']=='TopkDropoutStrategy'
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
src=inspect.getsource(TopkDropoutStrategy.generate_trade_decision)
assert 'get_step_time(trade_step, shift=1)' in src
print('RESULT identity',P.parent.name,'TopkDropoutStrategy previous trade step', {k:v for k,v in strategy['kwargs'].items() if k!='signal'})
def digest(value):return sha(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
for text in ('2019-02-13','2019-02-14','2019-02-15','2020-03-02','2020-03-03','2020-03-04'):
    d=pd.Timestamp(text); i=r.index.get_loc(d); assert i>0
    h={s:float(pos[d].get_stock_amount(s)).hex() for s in pos[d].get_stock_list()}
    rec=obj.order_indicator_his[d].data
    frame=pd.DataFrame({k:pd.Series(np.asarray(rec[k].data),index=rec[k].index.tolist()) for k in ('amount','deal_amount','trade_dir','trade_price')}).sort_index()
    def canonical(keys):return [[str(s),*[float(row[k]).hex() for k in keys]] for s,row in frame.iterrows()]
    trades={side:sorted(str(s) for s,row in frame.iterrows() if row.deal_amount>0 and int(row.trade_dir)==flag) for side,flag in [('buy',1),('sell',0)]}
    gross=float(r.at[d,'return']-r.at[d,'bench']); cost=float(r.at[d,'cost'])
    print('RESULT day',text,json.dumps(dict(signal_day=r.index[i-1].strftime('%Y-%m-%d'),gross=gross,cost=cost,net=gross-cost,members=digest(sorted(h)),quantities=digest(h),orders=digest(canonical(['amount','trade_dir'])),fills=digest(canonical(['deal_amount','trade_dir','trade_price'])),counts=[len(h),len(frame)],trades=trades),allow_nan=False))
PY
)
