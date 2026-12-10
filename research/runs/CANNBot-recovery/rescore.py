"""Rescore recovered historic ALSTM metric pairs with explicit reference scope."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PROJECT = RUNS.parent
OLD = PROJECT.parent / 'alstm'
sys.path.insert(0, str(PROJECT / 'tools'))
from formal_precision import DIGITS, metric, mse


def read(path):
    return json.loads(path.read_text())


registry = read(RUNS / 'Truncation-review/scores.json')
groups = registry['groups']
a0 = read(RUNS / 'native_seed_20261123/frozen_reference.json')
a0_mse = read(RUNS / 'TrainingSignal-review/a100_mse_archive.json')
history = read(OLD / 'runs/ALSTM-PROTOCOL-02/joint.json')
b_ref = {k: v['a100'] for k, v in history['metrics'].items()}
b_npu = {k: v['npu'] for k, v in history['metrics'].items()}
logs = (HERE / 'protocol_b_training.log').read_text()
b_epochs = re.findall(r'train -([0-9]+\.[0-9]{6}), valid -([0-9]+\.[0-9]{6})', logs)
b_best = re.findall(r'best score: .* @ (\d+)', logs)
assert len(b_epochs) == history['npu_epochs'] == 13 and b_best == ['2']
assert set(b_ref) == set(a0['metrics']) == set(groups['all'])


def score(values, reference):
    assert set(values) == set(reference) == set(groups['all'])
    rows = {key: metric(values[key], reference[key]) for key in groups['all']}
    return dict(
        counts={g: [sum(rows[k]['passes'][n] is True for k in keys) for n in DIGITS]
                for g, keys in groups.items()},
        passes={g: {n: [k for k in keys if rows[k]['passes'][n] is True] for n in DIGITS}
                for g, keys in groups.items()},
        metrics=rows,
    )


cases = [
    ('Protocol B NPU', history['npu_run'], b_npu, history['npu_wall'], history['a100_run'], b_ref),
]
for name, path, ref_id, reference in [
    ('candidate01', 'candidate01.json', history['a100_run'], b_ref),
    ('C-Pilot', 'C-Pilot/npu.json', None, None),
    ('C-Pilot replicate', 'C-Pilot/replication01/npu.json', None, None),
]:
    if reference is None:
        cp_ref = read(RUNS / 'C-Pilot/a100.json')
        ref_id, reference = cp_ref['id'], cp_ref['metrics']
    row = read(RUNS / path)
    cases.append((name, row['id'], row['metrics'], row['seconds'], ref_id, reference))

scored = {
    name: dict(recorder=recorder, seconds=seconds, pair_reference=ref_id,
               against_pair_reference=score(values, reference), against_current_a0=score(values, a0['metrics']))
    for name, recorder, values, seconds, ref_id, reference in cases
}
for column, name in enumerate(('train', 'valid')):
    scored['Protocol B NPU'].setdefault('mse_vs_current_a0', {})[name] = mse(b_epochs, a0_mse['recorded_mse'], column)
    scored['Protocol B NPU'].setdefault('mse_vs_protocol_b_a100', {})[name] = mse(b_epochs, None, column)

out = dict(rule='Decimal ROUND_DOWN signed fixed-point token', current_a0=a0['id'],
           protocol_b_epochs=dict(recorded_mse=b_epochs, best_zero=int(b_best[0]), digits=6,
                                  a100_b_recorded_mse=None, a100_b_mse_status='UNKNOWN'),
           comparison=scored, existing_rescore_registry='../Truncation-review/scores.json',
           registry_count=len(registry['runs']))
(HERE / 'historical_scores.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
for name, row in scored.items():
    for k in ('against_pair_reference', 'against_current_a0'):
        print(name, k, row[k]['counts']['all'], row[k]['counts']['signal'])
for key, data in scored['Protocol B NPU']['mse_vs_current_a0'].items():
    print(key, data['counts'], data['max_logged_error'])
