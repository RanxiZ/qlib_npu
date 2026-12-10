"""Compare available sides of the single authorized trial with the frozen references."""
import json
from decimal import Decimal
from pathlib import Path

root = Path(__file__).resolve().parents[1]
trial = root / 'runs/C-Pilot'
base = json.loads((root.parent/'alstm/runs/rank_abcd.json').read_text())['metrics']
values = {'A100_B': base['A'], 'NPU_B': base['C']}
for side in ('NPU', 'A100'):
    path = trial / (side.lower()+'.json')
    if path.exists():
        values[side] = json.loads(path.read_text())['metrics']

def compare(left, right):
    assert set(left) == set(right) == set(base['A']) and len(left) == 22
    rows = {}
    groups = {key: [] for key in ('overall','model','signal','backtest','benchmark','trade')}
    lost = []
    for key in left:
        x,y = Decimal(left[key]),Decimal(right[key])
        digits = {}
        for d in (6,7,8):
            a,b = round(x,d),round(y,d)
            half = Decimal(5).scaleb(-d-1)
            digits[d] = dict(left=str(a),right=str(b),passed=a==b,
                             left_to_right=str(max(0,abs(x-b)-half)),
                             right_to_left=str(max(0,abs(y-a)-half)))
        group = 'signal' if not key.startswith('1day.') else 'backtest' if 'excess_return' in key else 'benchmark' if 'benchmark' in key else 'trade'
        for name in ['overall',group]+(['model'] if group in ('signal','backtest') else []):
            groups[name].append(key)
        if round(Decimal(base['A'][key]),6)==round(Decimal(base['C'][key]),6) and not digits[6]['passed']:
            lost.append(key)
        rows[key] = dict(left=str(x),right=str(y),left_minus_right=str(x-y),absolute=str(abs(x-y)),digits=digits)
    counts = {g:[sum(rows[k]['digits'][d]['passed'] for k in keys) for d in (6,7,8)] for g,keys in groups.items()}
    return dict(counts=counts,baseline_passes_lost=lost,metrics=rows)

if __name__ == '__main__':
    pairs=[('A100','NPU'),('A100','A100_B'),('NPU','NPU_B'),('NPU','A100_B'),('A100_B','NPU_B')]
    result={f'{l} vs {r}':compare(values[l],values[r]) for l,r in pairs if l in values and r in values}
    (trial/'comparisons.json').write_text(json.dumps(result,indent=2)+'\n')
    for pair,item in result.items():
        print(pair,item['counts'],item['baseline_passes_lost'])
