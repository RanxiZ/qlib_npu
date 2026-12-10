from pathlib import Path
from datetime import datetime,timezone,timedelta
from decimal import Decimal
import json,re,uuid,sys
p=Path(__file__).resolve().parent;root=p.parents[1]
s=json.loads((p/'scores.json').read_text());r=json.loads((p/'receipt.json').read_text());q=(p/'qrun.log').read_text()
best=re.findall(r'best score: ([^ ]+) @ (\d+)',q);epochs=re.findall(r' - train (-?[\d.]+), valid (-?[\d.]+)',q)
assert len(best)==1 and int((p/'exit.status').read_text())==0 and 'FIRST_UPDATE_VERIFIED FUSED_LAYERS' in q and 'COVERAGE' in q
peak=int(re.search(r'PEAK_BYTES (\d+)',q).group(1));pid=re.search(r'\[(\d+):MainThread\]',q).group(1)
dev=(p/'device.txt').read_text();processes=set(re.findall(r'^\|\s*0\s*\|\s*(\d+)\s*\|[^|]+\|\s*\d+\s*\|',dev,re.M));foreign=sorted(processes-{pid})
summary=dict(candidate='FirstInputHF32-FusedCellTrainOnly',recorder=r['id'],counts=s['counts'],changes_vs07=s['changes_by_baseline']['mspec07'],seconds=r['seconds'],formal_performance_pass=Decimal(r['seconds'])<=Decimal('418.008'),epochs=len(epochs),best_epoch=int(best[0][1]),peak_allocated_bytes=peak,foreign_pid=foreign,exit_status=0,full_qrun_runs=1,fixed_weight_runs=0,decision=sys.argv[1],note=sys.argv[2],formal_acceptance='0/5')
(p/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
(p/'decision.md').write_text(summary['decision']+'\n'+summary['note']+'\n')
with (p/'report.md').open('a') as f:
 f.write('\n\n'+summary['decision']+'\n'+summary['note']+'\n\n|原07七项缺口|07四位距离|本次距离|\n|---|---:|---:|\n')
 for k,v in s['metrics'].items():
  if v['mspec07']['distance4']!='0':f.write(f"|{k}|{v['mspec07']['distance4']}|{v['distance4']}|\n")
f=root/'state.json';state=json.loads(f.read_text());state['MSPEC17'].update(summary,status='complete',used=1,report='runs/MSPEC-17/report.md');f.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
with (root/'candidate_decisions.jsonl').open('a') as f:f.write(json.dumps({'project':'MSPEC-17',**summary},ensure_ascii=False)+'\n')
with (root/'cross_model_guide.md').open('a') as f:f.write('\nMSPEC17：MSPEC07投影规范+仅训练融合cell；'+summary['note']+' 详见runs/MSPEC-17/report.md。\n')
eid='ALSTM-MSPEC17-'+uuid.uuid4().hex[:12];h=root.parent/'_handoff';event=dict(event_id=eid,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),source='ALSTM',project='MSPEC-17',targets=['GRU','TCN','Transformer'],confirmed=summary['decision']+' '+summary['note'],data=summary,evidence=[str(p/n) for n in ['run.py','frozen_spec.json','scores.json','report.md','summary.json','qrun.log']],closed='本次组合按完整业务独立裁决，不枚举相近阶段组合',reusable='train_epoch显式阶段切换；融合cell双偏置只应用一次，完整梯度传回可训练外部投影',scope='仅seed20261123单次完整训练；与TSPEC02、其他模型固定权重结果不混淆',next_action=summary['note'])
out=h/'ALSTM'/f'{eid}.json';temp=out.with_name('.'+eid+'.tmp');temp.write_text(json.dumps(event,ensure_ascii=False,indent=2));assert not out.exists();temp.rename(out);(p/'event_id.txt').write_text(eid+'\n');print(eid)
