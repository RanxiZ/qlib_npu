"""Compare the one NPU inference candidate to the frozen and candidate production and FP64 outputs."""
import json
from cpilot_compare import compare,root,trial
def load(path):
    return json.loads(path.read_text())
actual=load(trial/'readout_full.json')
original=load(root.parent/'alstm/runs/rank_abcd.json')['metrics']
references={'A100_protocol_B':original['A'],'NPU_protocol_B':original['C']}
for tag in ('a100','npu','a100_fp64','npu_fp64'):
    references[tag]=load(trial/f'{tag}.json')['metrics']
results={tag:compare(ref,actual['metrics']) for tag,ref in references.items()}
(trial/'readout_comparison.json').write_text(json.dumps(results,indent=2)+'\n')
for tag,r in results.items():
    print(tag,r['counts']['overall'],r['counts']['model'],r['counts']['signal'],r['baseline_passes_lost'],[(r['metrics'][k]['left_minus_right'],r['metrics'][k]['digits'][6]) for k in ('Rank IC','Rank ICIR')])
