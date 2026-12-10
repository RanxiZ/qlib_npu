import json
import sys
from pathlib import Path

directory = Path(__file__).resolve().parent
sys.path.insert(0, str(directory.parents[1]/'tools'))
from formal_precision import DIGITS, metric

def load(path):
    return json.loads(path.read_text())

result = load(directory/'signal_result.json')
assert (directory/'exit.status').read_text().strip() == '0'
assert all(result['checks'].values()) and result['samples']==261207 and result['days']==871
reference = load(directory.parent/'native_seed_20261123/frozen_reference.json')
assert reference['id']=='6a6385578a6b46b69c3ddfed80dcbd58'
baseline = load(directory.parent/'Stage1-last-gap/result.json')['metrics']
assert set(result['metrics'])==set(baseline)
scores={k:metric(v,reference['metrics'][k]) for k,v in result['metrics'].items()}
base_scores={k:metric(v,reference['metrics'][k]) for k,v in baseline.items()}
counts=[sum(v['passes'][n] is True for v in scores.values()) for n in DIGITS]
record={'candidate':result['candidate'],'reference':reference['id'],'baseline':baseline,
        'scores':scores,'counts':counts,'baseline_counts':[sum(v['passes'][n] is True for v in base_scores.values()) for n in DIGITS],
        'four_signal_gate':counts[0]==4,'seconds':(directory/'seconds').read_text().strip()}
(directory/'scores.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
