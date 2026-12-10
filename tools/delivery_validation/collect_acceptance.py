"""CPU-only business/delivery scoring after the sole qrun; never loads params.pkl."""
import pathlib,sys,json,re,hashlib,subprocess
from decimal import Decimal, ROUND_DOWN
import pandas as pd
from qlib.contrib.evaluate import risk_analysis
base=pathlib.Path(sys.argv[1]);repo=base/'qlib';log=(base/'full_fifo_qrun.log').read_text();events=[]
for line in log.splitlines():
 if line.startswith('{'):
  try:v=json.loads(line)
  except json.JSONDecodeError:continue
  if 'event' in v:events.append(v)
ex=next(x for x in events if x['event']=='task_exit');acq=next(x for x in events if x['event']=='lease_acquired')
assert ex['code']==0 and not ex['tainted'] and not ex['timed_out']
assert sum(x['event']=='task_exit' for x in events)==1
art,=list((repo/'examples/mlruns').glob('*/*/artifacts/pred.pkl'));art=art.parent
metrics={f.name:f.read_text().splitlines()[-1].split()[1] for f in (art.parent/'metrics').iterdir() if f.is_file()}
report=pd.read_pickle(art/'portfolio_analysis/report_normal_1day.pkl');metrics.update({'1day.benchmark.'+k:repr(float(v)) for k,v in risk_analysis(report.bench,freq='1day').risk.items()})
pred=pd.read_pickle(art/'pred.pkl');label=pd.read_pickle(art/'label.pkl')
assert len(pred)==261207 and pred.sort_index().index.equals(label.sort_index().index)
ref=json.loads((repo/'research/runs/MSPEC-07/receipt.json').read_text());keys=list(ref['series']);assert len(keys)==22
comparison={k:{'MSPEC07':ref['series'][k][-1],'delivery':metrics[k],'equal':Decimal(ref['series'][k][-1])==Decimal(metrics[k])} for k in keys}
epochs=[int(x) for x in re.findall(r'Epoch(\d+):',log)];best=re.findall(r'best score:.*?@\s*(\d+)',log)
assert epochs==list(range(13)) and best and int(best[-1])==2
files={}
for name in ['params.pkl','pred.pkl','label.pkl','portfolio_analysis/report_normal_1day.pkl','portfolio_analysis/port_analysis_1day.pkl','portfolio_analysis/indicator_analysis_1day.pkl']:
 p=art/name;files[name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
import qlib
installed={}
for n in ['alstm_mspec07.py','alstm_mspec07_projection.py','pytorch_alstm_ts.py','npu_rnn.py']:
 p=pathlib.Path(qlib.__file__).parent/'contrib/model'/n;installed[n]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()};assert p.read_bytes()==(repo/'qlib/contrib/model'/n).read_bytes()
r=dict(state='FULL_STANDARD_QRUN_PASS',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),remote_origin=subprocess.check_output(['git','remote','get-url','origin'],cwd=repo,text=True).strip(),default='MSPEC-07',command='qrun benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml',cwd=str(repo/'examples'),python=sys.executable,exit_code=int((base/'full_qrun.exit').read_text()),fifo_ticket=acq['ticket'],task_seconds=ex['task_seconds'],queue_seconds=acq['queue_wait_seconds'],qrun_seconds=(base/'qrun.seconds').read_text().strip(),tainted=ex['tainted'],timed_out=ex['timed_out'],lease_released=any(x['event']=='lease_released' for x in events),release_inventory=next(x['inventory'] for x in reversed(events) if x['event']=='release_check'),epochs=len(epochs),best_zero_based=int(best[-1]),predictions=len(pred),trading_days=len(report),recorder=art.parent.name,artifact_root=str(art.resolve()),recorder_status=(art.parent/'meta.yaml').read_text(),metrics=comparison,metrics_exact_equal=sum(x['equal'] for x in comparison.values()),artifacts=files,installed_sources=installed,epoch_score_displays=re.findall(r'train (-?[0-9.]+), valid (-?[0-9.]+)',log),epoch_raw_MSE='UNKNOWN; six-place displayed negative scores only',index_comparison='same logical index after sort; original order differs',log=str(base/'full_fifo_qrun.log'),installation_log=str(base/'install.log'))
r['metrics_8dp_equal']=sum(Decimal(v['MSPEC07']).quantize(Decimal('0.00000001'),rounding=ROUND_DOWN)==Decimal(v['delivery']).quantize(Decimal('0.00000001'),rounding=ROUND_DOWN) for v in comparison.values())
assert r['lease_released'] and not r['release_inventory']['pids'] and len(report)==871
# Functional delivery acceptance is separate from exact scalar reproduction; retain every actual difference.
(base/'acceptance_result.json').write_text(json.dumps(r,indent=2)+'\n');print('ALSTM_DELIVERY_RESULT_BEGIN');print(json.dumps(r));print('ALSTM_DELIVERY_RESULT_END')
