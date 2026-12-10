"""Summarize the leased NPU run without extrapolating sampled values."""
import argparse
import json
from pathlib import Path

from compare import CASES, NAMES, pair, rows


def summarize(path):
    text = path.read_text().splitlines()
    events = [json.loads(line) for line in text if line.startswith('{"event":')]
    output = {k:[row for row in events if row['event']==k] for k in
              ('enqueued','lease_acquired','device_start','device_in_run','task_exit','release_check','lease_released')}
    evidence = rows(path)
    complete = set(evidence)==set(CASES) and 'DEVICE_EXIT 0' in text
    verified = complete and all(len(output[k])==1 for k in
                                ('lease_acquired','device_start','task_exit','lease_released'))
    if not verified:
        return {'status':'UNKNOWN_INCOMPLETE','queue':output}
    start = output['device_start'][0]['inventory']
    end_inventory = output['release_check'][-1]['inventory']
    clean = (not output['task_exit'][0]['tainted'] and not output['task_exit'][0]['timed_out']
             and not start['pids'] and not end_inventory['pids']
             and all(not d['external_pids'] and not d['unknown_pids'] for d in output['device_in_run']))
    result = {'status':'COMPLETE','contention_observed':not clean,
              'monitor_scope':'device inventory at start/end and queue sampling in between',
              'queue_wait_seconds':output['lease_acquired'][0]['queue_wait_seconds'],
              'task_seconds':output['task_exit'][0]['task_seconds'],
              'performance_scope':'paired cell forward+VJP including wrapper; excludes preparation and projections',
              'queue':output,'cases':[]}
    for key in CASES:
        row = evidence[key]
        result['cases'].append(dict(layer=key[0],step=key[1],inputs=row['inputs'],layout=row['layout'],
            medians_us=row['synchronized_cell_us'], samples_us=row['cell_samples_us'],
            shared_vs_mature={name:pair(row['aligned'][name],row['mature'][name])
                              for name in NAMES if name!='workspace'},
            shared_vs_mspec07={name:pair(row['aligned'][name],row['mspec07'][name])
                               for name in NAMES if name!='workspace'}))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('receipt',type=Path,nargs='?',default=Path(__file__).with_name('npu.log'))
    args=p.parse_args()
    print(json.dumps(summarize(args.receipt),indent=2,allow_nan=False))
