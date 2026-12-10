"""Score only ALSTM rows with strict CUDA kernel and complete operand identity."""
import argparse
import json
import math
from pathlib import Path

PREFIX = 'ALSTM_NATIVE_PAIR '
END = 'ALSTM_NATIVE_PAIR_DONE_NO_UPDATE'
CASES = ((0, 1), (1, 19))
NAMES = ('Y', 'workspace', 'dI', 'dG', 'dHprev', 'db_input', 'db_recurrent')


def rows(path):
    if path is None or not path.exists():
        return {}
    lines = path.read_text().splitlines()
    if END not in lines:
        return {}
    records = [json.loads(line[len(PREFIX):]) for line in lines if line.startswith(PREFIX)]
    table = {(row['layer'],row['step']):row for row in records}
    assert len(table) == len(records)
    return table


def pair(candidate, reference):
    if candidate is None:
        return dict(status='UNKNOWN_WORKSPACE_NOT_EXPOSED')
    assert candidate['shape'] == reference['shape']
    a,b = candidate['points'],reference['points']
    assert len(a) == len(b) == 32 and all(map(math.isfinite,a+b))
    err = sorted(abs(x-y) for x,y in zip(a,b))
    rms = math.sqrt(sum(d*d for d in err)/32)
    ref_rms = math.sqrt(sum(d*d for d in b)/32)
    exact = candidate['sha'] == reference['sha']
    assert not exact or err[-1] == 0
    return dict(status='EXACT_FULL_HASH' if exact else 'COORDINATES_ONLY',
                full_stats='ZERO' if exact else 'UNKNOWN',
                max=err[-1], mae=sum(err)/32, rms=rms,
                relative_rms=rms/ref_rms if ref_rms else None,
                p99=err[-2]+.69*(err[-1]-err[-2]),
                reference_sha=reference['sha'],candidate_sha=candidate['sha'])


def score(npu, a100):
    for case in CASES:
        x,y = npu.get(case),a100.get(case)
        if x is None or y is None:
            yield dict(layer=case[0],step=case[1],status='UNKNOWN_NO_COMPLETE_RECEIPT')
            continue
        assert x['role']=='950PR' and y['role']=='A100_ATen'
        if len(x['inputs']) != 6 or x['inputs'] != y['inputs'] or not all(
            any(key in symbol for symbol in y['kernels'])
            for key in ('gru_cell_forward','gru_cell_backward')
        ):
            yield dict(layer=case[0],step=case[1],status='UNKNOWN_INPUT_UPSTREAM_OR_DISPATCH_MISMATCH')
            continue
        yield dict(layer=case[0],step=case[1],status='VERIFIED_PAIRED_ATEN_ONLY',
                   inputs=x['inputs'], kernels=y['kernels'],
                   metrics={arm:{k:pair(x[arm].get(k),y['outputs'][k]) for k in NAMES}
                            for arm in ('aligned','mature')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--npu', type=Path, default=Path(__file__).with_name('native_pair_npu.log'))
    parser.add_argument('--a100', type=Path)
    args = parser.parse_args()
    print(json.dumps(list(score(rows(args.npu),rows(args.a100))), indent=2,allow_nan=False))
