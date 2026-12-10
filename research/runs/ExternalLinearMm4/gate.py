"""Gate the single frozen production layout against the MSPEC-13 A100 witness."""
import json
from math import isfinite, sqrt
from pathlib import Path

here = Path(__file__).resolve().parent
local = json.loads((here/'preflight.json').read_text())
a100 = json.loads((here.parent/'MSPEC-13/a100_upstream_receipt.json').read_text())
reference = a100['outputs']['P']
matched = (a100['status'] == 0 and local['operands'] == a100['operands']
           and local['reference_sha'] == reference['reference_sha'])
for entry in local['arms'].values():
    if matched and 'coords' in entry:
        assert len(entry['coords']) == len(reference['coords']) == 32
        diff = [x-y for x,y in zip(entry['coords'], reference['coords'])]
        entry['a100_32_rms'] = sqrt(sum(d*d for d in diff)/32)
        entry['a100_32_max'] = max(map(abs,diff))
        entry['a100_32_changed'] = sum(d!=0 for d in diff)
a = local['arms']
candidate=a['4_view']
checks=dict(operand_and_ref_identity=matched,
            complete_arms=all('error' not in a[k] and a[k].get('finite') for k in ('current','0_view','4_view')),
            executed_explicit4=candidate.get('workspace_rc')==candidate.get('execute_rc')==0,
            distinct_from_linear_and_mm0=bool(candidate.get('sha')) and candidate.get('sha') not in (a['current'].get('sha'),a['0_view'].get('sha')),
            paired_rms_improves=matched and candidate.get('a100_32_rms',float('inf')) < a['current'].get('a100_32_rms',-1),
            preflight_projection_median_below_1ms=isfinite(candidate.get('median_us',float('inf'))) and candidate.get('median_us',float('inf')) < 1000)
local.update(gate=checks, eligible=all(checks.values()), selected_layout='transpose')
(here/'local_comparison.json').write_text(json.dumps(local,indent=2))
print(json.dumps(checks))
for k,v in a.items():
    print(k,{x:v.get(x) for x in ['rms','max_abs','a100_32_rms','a100_32_max','median_us','sha','kernels','error']})
