from pathlib import Path
from decimal import Decimal as D, ROUND_HALF_EVEN, getcontext
import json

getcontext().prec = 50
here = Path(__file__).resolve().parent
def load(path):
    return json.loads((here / path).read_text())

cross = load('../GSPEC-04/scores.json')
fixed = load('../GSPEC-02/mixed_scores.json')
formal = load('../GSPEC-03/scores.json')
counts = {arm: [[0]*5 for _ in range(3)] for arm in 'ABCD'}
rows = {}
changes = {arm: {'added': [], 'lost': []} for arm in counts}
q = D('.0001')
for name, metric in cross['metrics'].items():
    ref = D(metric['reference'])
    target = ref.quantize(q, rounding=ROUND_HALF_EVEN)
    lo, hi = target-q/2, target+q/2
    row = dict(reference=str(ref), interval=[str(lo), str(hi)],
               endpoints_included=int(target/q)%2==0, arms={})
    for arm, data in metric['arms'].items():
        val = D(data['raw'])
        delta = val-ref
        passes = [val.quantize(u, rounding=ROUND_HALF_EVEN)==ref.quantize(u, rounding=ROUND_HALF_EVEN)
                  for u in (D(1).scaleb(-i) for i in range(4,9))]
        assert passes == data['pass_4_to_8']
        for i, ok in enumerate(passes):
            counts[arm][0][i] += ok
            counts[arm][1+int(name.startswith('1day.'))][i] += ok
        row['arms'][arm] = dict(raw=str(val), signed=str(delta), absolute=str(abs(delta)),
                                relative=str(abs(delta/ref)), distance4=str(max(D(0),lo-val,val-hi)),
                                passes=passes)
    assert D(row['arms']['B']['raw'])==D(fixed['metrics'][name]['mixed'])
    assert D(row['arms']['D']['raw'])==D(formal['metrics'][name]['MixedProjection']['value'])
    for arm in counts:
        ok = row['arms'][arm]['passes'][0]
        was = row['arms']['D']['passes'][0]
        if ok != was:
            changes[arm]['added' if ok else 'lost'].append(name)
    rows[name] = row
assert counts == cross['counts']
effects = {}
for side in ('with','without'):
    p = f'1day.excess_return_{side}_cost.'
    a, d = [{k: D(rows[p+k]['reference'] if arm=='A0' else rows[p+k]['arms'][arm]['raw'])
             for k in ('mean','std','information_ratio','annualized_return')} for arm in ('A0','D')]
    n = a['annualized_return']/a['mean']
    mean_effect = (d['mean']-a['mean'])*n.sqrt()/a['std']
    std_effect = d['mean']*n.sqrt()*(1/d['std']-1/a['std'])
    effects[side] = dict(mean_delta=str(d['mean']-a['mean']), std_delta=str(d['std']-a['std']),
                         ir_mean_effect=str(mean_effect), ir_std_effect=str(std_effect))
(here/'scores.json').write_text(json.dumps(dict(counts=counts,changes_vs_D=changes,metrics=rows,ir_diagnostics=effects),indent=2)+'\n')
print(changes,effects)
