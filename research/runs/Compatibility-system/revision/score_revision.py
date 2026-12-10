"""Local-only four-way comparison against the frozen A100 receipt."""
import argparse
import json
import math
from pathlib import Path
import sys

from identity import digest, fail_if, read_revision

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'pair_v2'
sys.path.insert(0,str(BASE))
from compare import CASES, NAMES, compare, cuda_receipt, rows


def leased_rows(path, manifest_sha, version):
    lines = path.read_text().splitlines()
    events = [json.loads(s) for s in lines if s.startswith('{"event":')]
    by_event = {s['event']:s for s in events}
    leased,started,ended,released = (by_event[k] for k in (
        'lease_acquired','device_start','task_exit','lease_released'))
    fail_if(leased.get('model')!='ALSTM' or leased.get('task')!='ALSTM-shared-revision-pair'
            or leased['ticket']!=released['ticket']
            or started['inventory'].get('physical')!='0000:91:00.0'
            or started['inventory'].get('pids')
            or ended.get('tainted') is not False or ended.get('timed_out') is not False
            or ended.get('code')!=0, 'invalid or contaminated revision lease')
    result = rows(path)
    fail_if(set(result)!=set(CASES) or any(
        r.get('revision')!=dict(version=version,manifest_sha=manifest_sha)
        or set(r.get('revised',{}))!=set(NAMES) for r in result.values()
    ),'revision receipt cases, identity or output contract mismatch')
    return result


def holdout(candidate, reference, indices):
    if candidate is None:
        return None
    a,b = candidate['points'],reference['points']
    d = sorted(abs(a[i]-b[i]) for i in indices)
    rms = math.sqrt(sum(x*x for x in d)/len(d))
    rrms = math.sqrt(sum(b[i]**2 for i in indices)/len(d))
    k = .99*(len(d)-1)
    low = int(k)
    return dict(max=d[-1],mae=sum(d)/len(d),rms=rms,relative_rms=rms/rrms if rrms else None,
                p99=d[low]+(k-low)*(d[min(low+1,len(d)-1)]-d[low]))


def review(receipt, package, manifest_sha):
    manifest = read_revision(package,manifest_sha)
    frozen = json.loads((BASE/'frozen_pair_manifest.json').read_text())
    for file, checksum in frozen['frozen_files'].items():
        fail_if(digest(BASE/file)!=checksum,f'frozen file changed: {file}')
    reference = cuda_receipt(BASE/'a100_receipt.log')
    fail_if(list(reference.values())!=frozen['cases'],'native manifest differs from frozen receipt')
    baseline = rows(BASE/'npu.log')
    revised = leased_rows(receipt,manifest_sha,manifest['version'])
    comparisons = list(compare(reference,baseline,revised))
    selection = json.loads((HERE/'holdout.json').read_text())
    for case in comparisons:
        key = case['layer'],case['step']
        fail_if(case['status']!='VERIFIED_PAIRED_ATEN_ONLY'
                or 'status' in case['metrics']['revised'],'revised native identity mismatch')
        ref,r,base = reference[key]['outputs'],revised[key],baseline[key]
        case['revised_timing_us'] = r['synchronized_cell_us']
        case['holdout'] = {
            arm:{name:holdout(output.get(name),ref[name],selection['reserved_indices']) for name in NAMES}
            for arm,output in [('mspec07',base['mspec07']),('mature',base['mature']),
                               ('aligned',base['aligned']),('revised',r['revised'])]
        }
    return dict(version=manifest['version'],manifest_sha=manifest_sha,receipt_sha=digest(receipt),
                scope='CUDA ATen fused sampled and exact hashes; cuDNN and full ALSTM remain UNKNOWN',
                holdout=selection,comparisons=comparisons)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('receipt',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('manifest_sha')
    a = p.parse_args()
    print(json.dumps(review(a.receipt,a.manifest,a.manifest_sha),indent=2,allow_nan=False))
