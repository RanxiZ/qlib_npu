"""Decode paired receipts and compare only verified, identical boundary inputs."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from compare_native import CASES, NAMES, pair, rows

RULE = 'linspace-integer-32-row-major-v1'


def cuda_receipt(path):
    if path is None or not path.exists():
        return {}
    lines = path.read_text().splitlines()
    begin = 'A100_COPY_BEGIN ALSTM_NATIVE_PAIR_V2'
    end = 'A100_COPY_END ALSTM_NATIVE_PAIR_V2 status=0'
    if lines.count(begin)!=1 or lines.count(end)!=1:
        return {}
    a,b = lines.index(begin),lines.index(end)
    if a>=b:
        return {}
    lease = [json.loads(line) for line in lines[a+1:b] if line.startswith('{"event":')]
    by_event = {row['event']:row for row in lease}
    if not {'lease_acquired','task_exit','lease_released'} <= by_event.keys():
        return {}
    acquired, run, released = [by_event[key] for key in ('lease_acquired','task_exit','lease_released')]
    if (acquired.get('task')!='ALSTM-native-pair-v2' or acquired.get('model')!='ALSTM'
            or acquired.get('ticket')!=released.get('ticket') or run.get('code')!=0
            or run.get('timed_out') is not False or run.get('tainted') is not False):
        return {}
    payloads = [line.split() for line in lines[a+1:b] if line.startswith('PAIR_ZLIB ')]
    if len(payloads)!=1:
        return {}
    _, digest, encoded = payloads[0]
    raw = zlib.decompress(base64.b64decode(encoded,validate=True))
    assert hashlib.sha256(raw).hexdigest()==digest
    records = json.loads(raw)
    table = {(x['layer'],x['step']):x for x in records}
    assert len(table)==len(records)==2 and set(table)==set(CASES)
    return table


def same_inputs(a,b):
    return (a.get('coordinate_rule')==b.get('coordinate_rule')==RULE and
            len(a.get('inputs',[]))==len(b.get('inputs',[]))==6 and a['inputs']==b['inputs'] and
            len(a.get('layout',[]))==len(b.get('layout',[]))==6 and a['layout']==b['layout'])


def has_native_identity(ref):
    return (ref.get('role')=='A100_ATen' and 'A100' in ref.get('device','') and
            ref.get('torch')=='2.10.0a0+b4e4ee81d3.nv25.12' and
            ref.get('cudnn')==91700 and ref.get('tf32')==[True,True] and
            all(any(key in s for s in ref.get('kernels',[]))
                for key in ('gru_cell_forward','gru_cell_backward')))


def compare(a100,npu,revised):
    for layer,step in CASES:
        key = (layer,step)
        row = dict(layer=layer,step=step,scope='ATen CUDA fused cell boundary only',
                   cudnn_sequence='UNKNOWN_NOT_MEASURED',actual_alstm_sequence='UNKNOWN_NOT_PAIRED')
        ref, got = a100.get(key),npu.get(key)
        if ref is None or got is None:
            yield dict(row,status='UNKNOWN_NO_COMPLETE_RECEIPT',
                       missing=[name for name,x in [('A100',ref),('950PR',got)] if x is None])
            continue
        if not (has_native_identity(ref) and got.get('role')=='950PR' and same_inputs(got,ref)):
            yield dict(row,status='UNKNOWN_INPUT_UPSTREAM_LAYOUT_OR_DISPATCH_MISMATCH')
            continue
        variants = ('mspec07','mature','aligned')
        metrics = {arm:{name:pair(got[arm].get(name),ref['outputs'][name]) for name in NAMES}
                   for arm in variants if arm in got}
        metrics['revised']={'status':'UNKNOWN_NO_COMPLETE_RECEIPT'}
        r = revised.get(key)
        if r is not None:
            metrics['revised']={'status':'UNKNOWN_INPUT_UPSTREAM_OR_LAYOUT_MISMATCH'}
            if r.get('role')=='950PR' and same_inputs(r,ref) and 'revised' in r:
                metrics['revised']={name:pair(r['revised'].get(name),ref['outputs'][name]) for name in NAMES}
        yield dict(row,status='VERIFIED_PAIRED_ATEN_ONLY',layout=ref['layout'],
                   inputs=ref['inputs'],kernels=ref['kernels'],sample_count=32,
                   coordinate_rule=RULE,metrics=metrics)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--a100',type=Path)
    parser.add_argument('--npu',type=Path,default=Path(__file__).with_name('npu.log'))
    parser.add_argument('--revised',type=Path)
    args = parser.parse_args()
    print(json.dumps(list(compare(cuda_receipt(args.a100),rows(args.npu),rows(args.revised))),
                     indent=2,ensure_ascii=False,allow_nan=False))
