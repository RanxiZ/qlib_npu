from decimal import Decimal as D, ROUND_HALF_EVEN
from pathlib import Path
import json

here=Path(__file__).resolve().parent
data=json.loads((here.parent/'NativeQualification/scores.json').read_text())
ref=json.loads((here.parent/'NativeQualification/reference.json').read_text())['metrics']
digits=range(4,9)
def score(values):
    metrics={}
    for k,raw in values.items():
        a,x=D(ref[k]),D(raw)
        checks={}
        for d in digits:
            u=D(1).scaleb(-d)
            ac=a.quantize(u,rounding=ROUND_HALF_EVEN)
            xc=x.quantize(u,rounding=ROUND_HALF_EVEN)
            checks[d]={'reference':str(ac),'result':str(xc),'pass':ac==xc,'interval_distance':str(max(D(0),abs(x-ac)-u/2)),'endpoints_included':int(ac/u)%2==0}
        metrics[k]=dict(reference=str(a),value=str(x),signed=str(x-a),absolute=str(abs(x-a)),checks=checks)
    counts={}
    for name,keys in [('all',metrics),('signal',[k for k in metrics if not k.startswith('1day.')]),('backtest',[k for k in metrics if k.startswith('1day.')])]:
        counts[name]=[sum(metrics[k]['checks'][d]['pass'] for k in keys) for d in digits]
    return dict(counts=counts,metrics=metrics)
rows={}
table=['# 历史 GRU recorder 逐次计分','','每格顺序为四、五、六、七、八位。分母依次为 14、4、10。仅同 seed 且身份充分的运行可用于资格判断。','','|Recorder|来源|全部|信号|回测|','|---|---|---|---|---|']
for row in data['full']:
    s=score({k:v['npu'] for k,v in row['metrics'].items()})
    assert s['counts']['all'][2:]==row['counts']
    rows[row['id']]={'path':row['path'],'identity':row['identity'],**s}
    label=row['path'].split('/')[3] if row['path'].startswith('/workspace/gru_alignment/') else row['path'].split('/')[2]
    table.append('|'+ '|'.join([row['id'],label]+['/'.join(map(str,c)) for c in s['counts'].values()])+'|')
assert len(rows)==32
receipt=here/'receipt.log'
results={'reference':data['reference'],'digits':list(digits),'recorders':rows}
for l in receipt.read_text().splitlines():
    if l.startswith('metrics '):
        v=json.loads(l[8:]);assert v.keys()==ref.keys()
        results['fixed_weight']=score(v)
(here/'scores.json').write_text(json.dumps(results,indent=2)+'\n')
(here/'history.md').write_text('\n'.join(table)+'\n')
