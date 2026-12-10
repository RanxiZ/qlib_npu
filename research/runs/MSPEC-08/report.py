import json,sys,uuid
from pathlib import Path
from datetime import datetime
p=Path(__file__).resolve().parent
root=p.parents[1]
h=root.parent/'_handoff'
s=json.loads((p/'scores.json').read_text());r=json.loads((p/'receipt.json').read_text())
note=sys.argv[1]
summary={k:r[k] for k in ['seconds','backtest','peak','mae','rms','max_abs','counts','fingerprint','index','checkpoint']}
summary.update(rank_days=sum(x[1]>0 for x in r['days']),rank_rows=sum(x[1] for x in r['days']),top_days=sum(x[2]>0 for x in r['days']),top_replacements=sum(x[2] for x in r['days']),path_days={k:len(v) for k,v in r['paths'].items()})
for i,k in enumerate(('IC','Rank IC')):
    differences=[abs(row[i+2]-row[i]) for row in r['daily']['data'] if row[i] is not None and row[i+2] is not None]
    summary[k]=dict(days=len(differences),changed=sum(v>0 for v in differences),mae=sum(differences)/len(differences),max=max(differences))
(p/'summary.json').write_text(json.dumps(summary,indent=2))
lines=['# MSPEC-08 四臂交叉','',note,'','A 为 run10 原生完整训练，B 为其同权重 FirstInputHF32，C 为 MSPEC-07 权重原生重放，D 为 MSPEC-07 联合完整训练。','',
       '|指标|冻结 A0|A|B|C|D|B−A|D−C|C−A|D−B|交互|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,row in s['metrics'].items():
    lines.append('|'+ '|'.join([k,row['A0'],*[row['arms'][a]['raw'] for a in 'ABCD'],*row['effects']])+'|')
lines.extend(['','C 对 D 的业务摘要','',json.dumps(summary,ensure_ascii=False)])
(p/'report.md').write_text('\n'.join(lines)+'\n')
eid='ALSTM-MSPEC08-'+uuid.uuid4().hex[:12]
dest=h/'ALSTM'/(eid+'.json');tmp=dest.with_name('.'+eid)
event=dict(event_id=eid,time=datetime.now().astimezone().isoformat(),source='ALSTM',project='MSPEC-08',targets=['GRU','TCN','Transformer'],conclusion=note,data=dict(counts=s['counts'],summary=summary),evidence=[str(p/k) for k in ['report.md','scores.json','cross.py']],closed='不重复MSPEC-07联合候选',reusable='仅重放第四臂，逐项有符号交互分解',open_questions_and_scope='两套固定seed自然最佳权重；单次固定权重，不能代替独立重复训练',next_action=note)
tmp.write_text(json.dumps(event,ensure_ascii=False,indent=2));assert not dest.exists();tmp.rename(dest)
q=root/'state.json';j=json.loads(q.read_text());j['mspec08']=dict(status='complete',remaining=0,full_runs=0,counts=s['counts'],event=eid,decision=note,report='runs/MSPEC-08/report.md');q.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n')
with (root/'candidate_decisions.jsonl').open('a') as f:f.write(json.dumps(j['mspec08'],ensure_ascii=False)+'\n')
with (root/'cross_model_guide.md').open('a') as f:f.write('\n'+note+' 见 runs/MSPEC-08/report.md。\n')
print(eid,summary)
