from datetime import datetime
from pathlib import Path
import json,sys,uuid
p=Path(__file__).resolve().parent
root=p.parents[1]
s=json.loads((p/'scores.json').read_text())
r=json.loads((p/'receipt.json').read_text())
decision=sys.argv[1]
note=sys.argv[2]
h=root.parent/'_handoff'
eid='ALSTM-MSPEC07-'+uuid.uuid4().hex[:12]
data=dict(event_id=eid,time=datetime.now().astimezone().isoformat(),source='ALSTM',project='MSPEC-07',targets=['GRU','TCN','Transformer'],conclusion=note,
          data=dict(counts=s['counts'],comparisons=s['comparisons'],changes=s['changes'],seconds=r['seconds'],checkpoint=r['checkpoint']),
          evidence=[str(p/k) for k in ['report.md','scores.json','qrun.log','run.py']],closed='仅运行一次联合候选',
          reusable='同一原生入口限定L0整段输入HF32，配对固定权重与完整训练业务',
          open_questions_and_scope='seed 20261123 单次独立训练，正式重复验收尚未开始',next_action=note)
f=h/'ALSTM'/(eid+'.json')
t=f.with_name('.'+eid+'.tmp')
with t.open('x') as o:json.dump(data,o,ensure_ascii=False,indent=2)
assert not f.exists()
t.rename(f)
q=root/'state.json'
j=json.loads(q.read_text())
j['mspec07'].update(status='complete',decision=decision,counts=s['counts'],seconds=r['seconds'],recorder=r['id'],report='runs/MSPEC-07/report.md',event=eid)
q.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n')
with (root/'candidate_decisions.jsonl').open('a') as o:o.write(json.dumps(j['mspec07'],ensure_ascii=False)+'\n')
with (root/'cross_model_guide.md').open('a') as o:o.write('\n'+note+' 见 runs/MSPEC-07/report.md。\n')
with (p/'report.md').open('a') as o:o.write('\n'+note+'\n')
print(eid)
