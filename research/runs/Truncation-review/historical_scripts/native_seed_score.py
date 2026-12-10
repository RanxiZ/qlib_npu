"""Validate the pasted A100 text receipt and score archived NPU outputs locally."""
import argparse
import hashlib
import itertools
import json
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "runs/native_seed_20261123"
def load(path):
    return json.loads(path.read_text())
def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
def rounded(x, n):
    return x.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_EVEN)
def ingest(text):
    records = {}
    for line in text.splitlines():
        if line.startswith(("RESULT ", "REUSED ")):
            r = json.loads(line.split(" ", 1)[1])
            if r['id'] in records and r != records[r['id']]:
                raise ValueError("conflicting recorder " + r['id'])
            records[r['id']] = r
    rows = sorted(records.values(), key=lambda r:(r['start_ms'],r['id']))
    acc = load(root/'acceptance.json')
    groups = dict(acc['groups'])
    keys = set(itertools.chain.from_iterable(groups.values()))
    if len(rows)<5 or not rows or f"G1_PASS {len(rows)} earliest {rows[0]['id']}" not in text or 'status=0 dir=' not in text:
        raise ValueError("incomplete A100 receipt")
    for r in rows:
        e = r['identity']
        assert e['uuid']=='GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202' and e['seed']==20261123 and e['flags']==[True,True]
        assert e['model_sha']=='74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362' and e['adam_lr']==0.001
        assert set(r['metrics'])==keys and all(Decimal(v).is_finite() for v in r['metrics'].values())
    assert len({r['identity']['init'] for r in rows})==len({r['config_sha'] for r in rows})==1
    pairs = []
    for a,b in itertools.combinations(rows,2):
        counts = [sum(rounded(Decimal(a['metrics'][k]),n)==rounded(Decimal(b['metrics'][k]),n) for k in keys) for n in (6,7,8)]
        pairs.append([a['id'],b['id'],counts])
    assert all(p[2][1]==22 for p in pairs)
    first=rows[0]
    frozen=out/'frozen_reference.json'
    if frozen.exists() and load(frozen)!=first:
        raise ValueError("frozen reference conflict")
    groups.update(overall=sorted(keys),model=groups['signal']+groups['model_backtest'])
    result=[]
    for row in load(root/'runs/A0/inventory.json'):
        details={}
        for k,y in first['metrics'].items():
            x,y=Decimal(str(row['metrics'][k])),Decimal(y)
            digits={}
            for n in (6,7,8):
                a,b=rounded(x,n),rounded(y,n)
                half=Decimal(1).scaleb(-n)/2
                digits[n]=dict(candidate=str(a),reference=str(b),passed=a==b,candidate_to_reference=str(max(0,abs(x-b)-half)),reference_to_candidate=str(max(0,abs(y-a)-half)))
            details[k]=dict(candidate=str(x),reference=str(y),signed=str(x-y),absolute=str(abs(x-y)),digits=digits)
        result.append(dict(name=row['name'],kind=row['kind'],id=row['id'],identity=row['identity'],timing=row['timing'],seconds=row['seconds'],counts={g:[sum(details[k]['digits'][n]['passed'] for k in ks) for n in (6,7,8)] for g,ks in groups.items()},metrics=details))
    save(out/'a100_runs.json',rows);save(out/'pairwise.json',pairs);save(frozen,first);save(out/'scores.json',result)
    state=load(root/'state.json')
    state.update(formal_reference_recorder=first['id'],effective_formal_recorder=first['id'],frozen_protocol='A100 native qrun seed 20261123',status='G1 and G2 passed; cross-platform conditions require separate review',next='review native-seeded G4 and comparisons')
    state['native_seed_rebuild'].update(status='A100 stable and frozen',valid_a100=len(rows),reference=first['id'],scores='runs/native_seed_20261123/scores.json')
    acc.update(formal_reference_id=first['id'],effective_formal_recorder=first['id'],status='A100 fixed-seed reference frozen')
    save(root/'state.json',state);save(root/'acceptance.json',acc)
    print(first['id'],len(rows),len(pairs),'pairs;',len(result),'scored rows')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('receipt',type=Path)
    ingest(parser.parse_args().receipt.read_text())
