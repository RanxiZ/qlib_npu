"""Preserve both trials; calculate all available single- and cross-platform contrasts."""
import json
from decimal import Decimal
from cpilot_compare import compare,trial,base

repeat=trial/'replication01'
metrics={'A100_B':base['A'],'NPU_B':base['C']}
for side in ('a100','npu'):
    metrics[side+'1']=json.loads((trial/(side+'.json')).read_text())['metrics']
    if (repeat/(side+'.json')).exists():
        metrics[side+'2']=json.loads((repeat/(side+'.json')).read_text())['metrics']
pairs=[('a1002','a1001'),('npu2','npu1'),('a1002','npu2'),('a1001','npu1'),
       ('a1002','A100_B'),('npu2','NPU_B'),('npu2','A100_B'),('A100_B','NPU_B'),
       ('a1002','npu1'),('a1001','npu2')]
out={}
for l,r in pairs:
    if l in metrics and r in metrics:
        x=compare(metrics[l],metrics[r])
        x['exact_values']=sum(Decimal(metrics[l][k])==Decimal(v) for k,v in metrics[r].items())
        out[l+' vs '+r]=x
(repeat/'comparisons.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in out.items(): print(k,v['counts']['overall'],v['exact_values'])
