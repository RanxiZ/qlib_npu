#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '_handoff'))
from raw_precision import main, metric_report, mse, numbers, read, series


def archive():
    source = 'runs/Truncation-review/scores.json'
    data = read(ROOT / source)
    reports = {}
    a100_only = []
    for run in data['runs']:
        if run['scope'].startswith('A100'):
            a100_only.append({k: run[k] for k in ('id', 'name', 'source', 'scope')})
            continue
        reports[run['id']] = {
            'name': run['name'], 'source': run['source'], 'scope': run['scope'],
            'seconds': run['seconds'], 'trajectory_source': run['trajectory_source'],
            'natural_epochs': {'a100_epochs': data['reference_log']['epochs'],
                               'a100_best': data['reference_log']['best_epoch'],
                               'npu_epochs': run['epochs'], 'npu_best': run['best_epoch'],
                               'best_index_base': 0},
            'metrics': metric_report(numbers(run['metrics'])),
            'MSE': {k: mse(value['rows'], 'reference_log', 'candidate_log',
                           a100_rounded=True, npu_rounded=True) if value.get('rows') else
                    {'status': 'UNKNOWN', 'reason': value['status']}
                    for k, value in run['mse'].items()}}
    latest_source = 'runs/Compatibility-system/revision/NativeAct-V2/qrun/scores.json'
    latest = read(ROOT / latest_source)
    base = next(run for run in data['runs'] if run['name'] == 'MSPEC-07')
    metrics = series({key: value.get('reference') for key, value in latest['metrics'].items()},
                     {key: value.get('raw') for key, value in latest['metrics'].items()},
                     before={key: value.get('raw') for key, value in base['metrics'].items()})
    reports[latest['recorder']] = {
        'name': 'NativeAct-V2', 'source': latest_source, 'scope': 'independent_complete_seed20261123',
        'seconds': latest['qrun_seconds'], 'trajectory_source': latest_source,
        'natural_epochs': {'a100_epochs': data['reference_log']['epochs'],
                           'a100_best': data['reference_log']['best_epoch'],
                           'npu_epochs': latest['epochs'], 'npu_best': latest['best_epoch'],
                           'best_index_base': 0},
        'metrics': metric_report(metrics),
        'MSE': {split: mse([row for row in latest['trajectory'] if row['split'] == split],
                           'a0_rounded', 'mse', a100_rounded=True)
                for split in ('train', 'valid')},
    }
    return {'reference': data['reference_id'], 'archive': source, 'runs': reports,
            'excluded_a100_candidates': a100_only}


if __name__ == '__main__':
    main('ALSTM', archive)
