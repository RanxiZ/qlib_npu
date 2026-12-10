from pathlib import Path
from decimal import Decimal
import sys,json,re,importlib.util
root=Path('/Users/zranxi/Projects/qlib-npu/z30084427/alstm_phase2')
p=root/'runs/Compatibility-system/revision/NativeAct-V2/sequence_abc/layered/rna_full_validation'
sys.path.insert(0,str(root.parent/'_handoff'))
from raw_precision import compare,read
spec=importlib.util.spec_from_file_location('interval',p.parent/'mse_interval.py'); inter=importlib.util.module_from_spec(spec);spec.loader.exec_module(inter)
r=read(p/'receipt_cpu.json'); ref=read(root/'runs/native_seed_20261123/frozen_reference.json'); old=read(root/'runs/Compatibility-system/revision/NativeAct-V2/qrun/scores.json'); arch=read(root/'runs/Truncation-review/scores.json'); base=next(x for x in arch['runs'] if x['name']=='MSPEC-07'); groups=read(root/'acceptance.json')['groups']
log=(p/'qrun.log').read_text(); fifo=(p/'fifo.log').read_text()
events=[json.loads(x) for x in fifo.splitlines() if x.startswith('{"event":')]; events={x['event']:x for x in events}
assert events['task_exit']['tainted'] and events['task_exit']['code']==-15 and not events['task_exit']['timed_out']
assert events['lease_acquired']['ticket']==events['lease_released']['ticket']==124
assert events['device_start']['inventory']['physical']=='0000:91:00.0' and not events['device_start']['inventory']['pids']
assert 'COVERAGE ' in log and 'FIRST_UPDATE_VERIFIED FUSED_LAYERS' in log
orders=re.findall(r'^TRAIN_ORDER ([0-9a-f]{64})$',log,re.M)
obs=[json.loads(x.split(' ',1)[1]) for x in log.splitlines() if x.startswith('NATIVEACT_MSE ')]
assert len(orders)==len(obs)
assert orders==ref['train_order_by_epoch'][:len(orders)]
best,=re.findall(r'best score: [^ ]+ @ (\d+)',log)
metrics={}; rows=['|指标|A100 A0|MSPEC-07|NativeAct-V2|RNA|RNA−A0|绝对误差|一致位数 MSPEC/V2/RNA|','|---|---|---|---|---|---|---|---|']
for k in sum([groups[g] for g in ['signal','model_backtest','benchmark_derived','trade']],[]):
 a=ref['metrics'][k]; b=base['metrics'][k]['raw']; c=old['receipt']['series'][k][-1]; d=r['series'][k][-1]
 cs={name:compare(a,value) for name,value in [('MSPEC07',b),('NativeActV2',c),('RNA',d)]}; metrics[k]=cs
 digits='/'.join(str(cs[n]['matching_decimal_places']) for n in cs)
 rows.append(f"|{k}|{a}|{b}|{c}|{d}|{cs['RNA']['signed_error']}|{cs['RNA']['absolute_error']}|{digits}|")
trajectory=[]
for i,x in enumerate(obs):
 assert (x['epoch'],x['split'])==(i//2,('train','valid')[i%2])
 prev=next((v for v in old['trajectory'] if v['epoch']==x['epoch'] and v['split']==x['split']),None)
 display=prev['a0_rounded'] if prev else None
 trajectory.append(dict(x,a100_display=display,**(inter.verdict(display,x['mse']) if display else {'stage_verdict':'UNKNOWN'})))
phase=[json.loads(x.split(' ',1)[1]) for x in log.splitlines() if x.startswith('RNA_PHASE_TIME ')]
counts={g:{str(d):sum((metrics[k]['RNA']['matching_decimal_places']=='all' or isinstance(metrics[k]['RNA']['matching_decimal_places'],int) and metrics[k]['RNA']['matching_decimal_places']>=d) for k in keys) for d in [4,5,6,7,8]} for g,keys in dict(groups,all=list(metrics)).items()}
answer=dict(qualification='NUMERICAL_RESEARCH_ONLY_FIFO_TAINTED_NOT_PROMOTED',fifo_exit=events['task_exit'],recorder=r['id'],metrics=metrics,counts=counts,trajectory=trajectory,epochs=len(obs)//2,best_epoch=int(best),qrun_seconds=r['seconds'],queue_wait_seconds=events['lease_acquired']['queue_wait_seconds'],task_seconds=events['task_exit']['task_seconds'],phase_times=phase,speedup_a100=str(Decimal(ref['seconds'])/Decimal(r['seconds'])),speedup_mspec07=str(Decimal(base['seconds'])/Decimal(r['seconds'])),speedup_nativeact=str(Decimal(old['qrun_seconds'])/Decimal(r['seconds'])))
(p/'complete_review.json').write_text(json.dumps(answer,ensure_ascii=False,indent=2)+'\n')
(p/'metrics_table.md').write_text('\n'.join(rows)+'\n')
print(json.dumps({k:v for k,v in answer.items() if k not in ['metrics','trajectory','phase_times']},ensure_ascii=False,indent=2))
print('\n'.join(rows))
print(json.dumps(trajectory,ensure_ascii=False,indent=2))
