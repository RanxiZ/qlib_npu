import json
import math
from pathlib import Path

here=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text())
rows={r['tag']:r for p in here.glob('*.result.json') for r in [load(p)]}
base=rows['0_off_cube_last']
a100=load(here.parent/'MSPEC-14/a100_receipt.json')
forward={}
for tag,row in sorted(rows.items()):
    assert row['inputs']==base['inputs'],tag
    actual=row['outputs']
    equal={k:v['sha']==base['outputs'][k]['sha'] if k in base['outputs'] else None for k,v in actual.items()}
    entry=dict(settings=row['after'],same_as_0=equal,errors=row.get('errors',{}))
    if 'bridge' in actual:
        for k,source in [('X','X'),('W','W'),('b','bias')]:
            assert row['inputs'][k]==a100['identity'][source]
        assert actual['bridge']['reference_sha']==a100['identity']['reference']
        for arm in ['N','H']:
            if "coords" not in a100["outputs"][arm]: continue
            a=a100['outputs'][arm]['coords']
            b=actual['bridge']['coords']
            assert len(a)==len(b)==32
            delta=[x-y for x,y in zip(a,b)]
            entry['A100_'+arm]={'rms_32':math.sqrt(sum(x*x for x in delta)/32),'max_32':max(map(abs,delta))}
    forward[tag]=entry
(here/'comparison.json').write_text(json.dumps(forward,indent=2)+'\n')
for tag,v in forward.items():
    r=rows[tag]
    print(tag,v)
    print('  RMS', {k:f'{t["rms"]:.5g}' for k,t in r['outputs'].items()})
    print('  median us', {k:round(t['median_us'],1) for k,t in r['timings'].items()})
    print('  kernels',r.get('hardware'))
