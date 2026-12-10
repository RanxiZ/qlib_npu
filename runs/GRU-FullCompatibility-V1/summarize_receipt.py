"""Summarize actual FIFO receipt; never infer native compatibility."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
lines = (root / 'receipt.log').read_text().splitlines()
events, results = [], []
for line in lines:
    if line.startswith('{'):
        events.append(json.loads(line))
    elif line.startswith('RESULT '):
        _, tag, raw = line.split(' ', 2)
        results.append(dict(tag=tag, **json.loads(raw)))
steps = [r for r in results if r['tag'] == 'real_step']
complete = [r for r in results if r['tag'] == 'complete']
summary = {'queue_events':events,'results':results,
           'observed_updates':len(steps),
           'complete_marker':bool(complete),
           'business_precision':'UNKNOWN','native_full_gemm_error':'UNKNOWN',
           'full_qruns':0}
(root / 'result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'events':events[-3:], 'observed_updates':len(steps), 'complete':bool(complete)},ensure_ascii=False))
if complete:
    assert len(steps) == 2
    assert [s['number'] for s in steps] == [1,2]
    for s in steps:
        assert s['clip_value_3_verified'] and s['diagnostics_rng_unchanged']
        assert len(s['adam_steps']) == 10 and set(s['adam_steps'].values()) == {s['number']}
        assert all(v['official_vs_mature_rna']['max_abs'] == 0 for v in s['paired_dw'].values())
