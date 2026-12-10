set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd /tmp
/usr/local/python3.12.13/bin/python3.12 -u - <<'PY'
import pandas as pd, qlib, hashlib,json
from pathlib import Path
from qlib.backtest import backtest
from qlib.cli import run
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis,indicator_analysis
from decimal import Decimal,ROUND_HALF_EVEN
from ruamel.yaml import YAML
base=Path('/workspace/alstm_B_five_20261125'); cfg=YAML(typ='safe',pure=True).load((base/'seeded.yaml').read_text()); qlib.init(**cfg['qlib_init'])
a,=(base/'run01/mlruns').glob('*/*/artifacts'); p=pd.read_pickle(a/'pred.pkl'); l=pd.read_pickle(a/'label.pkl')
assert p.index.is_unique and l.index.is_unique and len(p)==len(l)==261207
pc=cfg['port_analysis_config']; pc['strategy']['kwargs']['signal']=p
ex=pc.get('executor',{'class':'SimulatorExecutor','module_path':'qlib.backtest.executor','kwargs':{'time_per_step':'day','generate_portfolio_metrics':True}})
port,ind=backtest(executor=ex,strategy=pc['strategy'],**pc['backtest']); r,pos=port['1day']; indic,obj=ind['1day']
old=pd.read_pickle(a/'portfolio_analysis/report_normal_1day.pkl'); assert r.index.equals(old.index)
ic,ric=calc_ic(p.iloc[:,0],l.iloc[:,0]); v={'IC':ic.mean(),'ICIR':ic.mean()/ic.std(),'Rank IC':ric.mean(),'Rank ICIR':ric.mean()/ric.std()}
for tag,x in [('benchmark',r.bench),('excess_return_without_cost',r['return']-r.bench),('excess_return_with_cost',r['return']-r.bench-r.cost)]:
 v.update({'1day.'+tag+'.'+k:float(n) for k,n in risk_analysis(x,freq='1day').risk.items()})
v.update({'1day.'+k:float(n) for k,n in indicator_analysis(indic).value.items()})
expected=json.loads((base/'run01/result.json').read_text())['metrics']; assert set(v)==set(expected) and len(v)==22
print('HASHSEED0_REPLAY',a.parent.name,'daily_rows',len(r),'max_daily_abs',(r[['return','bench','cost']]-old[['return','bench','cost']]).abs().max().to_dict(),'counts',[sum(Decimal(str(float(n))).quantize(q,rounding=ROUND_HALF_EVEN)==Decimal(expected[k]).quantize(q,rounding=ROUND_HALF_EVEN) for k,n in v.items()) for q in map(Decimal,['0.000001','0.0000001','0.00000001'])])
PY
