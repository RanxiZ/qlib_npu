#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '_handoff'))
from raw_precision import main, metric_report, mse, numbers, read


def archive():
    source = 'runs/Truncation-01/scores.json'
    data = read(ROOT / source)
    reports = {}
    for scope in ('complete_runs', 'diagnostics'):
        reports[scope] = {}
        for key, run in data[scope].items():
            report = {'name': run.get('name', key), 'source': run.get('source', source),
                      'scope': run.get('identity_scope', scope), 'seconds': run.get('timing'),
                      'metrics': metric_report(numbers(run['metrics'], 'value'))}
            trajectory = run.get('trajectory')
            if isinstance(trajectory, dict):
                report['natural_epochs'] = {k: trajectory[k] for k in
                    ('reference_epochs', 'reference_best_epoch', 'epochs', 'best_epoch')}
                report['natural_epochs']['best_index_base'] = 0
                report['MSE'] = {s: mse(trajectory['epoch_rows'], f'reference_{s}', f'candidate_{s}',
                                      a100_rounded=True, npu_rounded=True) for s in ('train', 'valid')}
            else:
                report['MSE_gap'] = trajectory or 'no paired trajectory in this archive'
            reports[scope][key] = report
    return {'reference': data['reference'], 'archive': source, **reports}


if __name__ == '__main__':
    main('GRU', archive)
