"""Score the authorized NativeAct-V2 receipt against frozen MSPEC-07 A0."""
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT/'tools'))
from formal_precision import DIGITS, metric, token

def load(path):
    return json.loads(path.read_text())

def main():
    raw = (HERE/'fifo.log').read_text()
    assert 'ALSTM_QRUN_EXIT 0' in raw and 'FIRST_UPDATE_VERIFIED FUSED_LAYERS' in raw
    assert 'COVERAGE ' in raw
    rows = raw.splitlines()
    events = [json.loads(s) for s in rows if s.startswith('{"event":')]
    by_type = {e['event']:e for e in events}
    lease = by_type['lease_acquired']
    assert lease['task']=='ALSTM-NativeAct-V2-full-qrun' and lease['model']=='ALSTM'
    assert lease['ticket']==by_type['lease_released']['ticket']
    run = by_type['task_exit']
    assert run['code']==0 and run['tainted'] is False and run['timed_out'] is False
    assert not by_type['device_start']['inventory']['pids']
    receipt, = (json.loads(line) for line in rows[rows.index('ALSTM_QRUN_RECEIPT')+1:]
                if line.startswith('{"fingerprint":'))
    ref = load(ROOT/'runs/native_seed_20261123/frozen_reference.json')
    a0 = load(ROOT/'runs/TrainingSignal-review/a100_mse_archive.json')
    assert ref['id']==a0['id']=='6a6385578a6b46b69c3ddfed80dcbd58'
    assert set(receipt['series'])==set(ref['metrics']) and len(ref['metrics'])==22
    ms = {k:metric(receipt['series'][k][-1],v) for k,v in ref['metrics'].items()}
    groups = load(ROOT/'acceptance.json')['groups']
    groups.update(model=groups['signal']+groups['model_backtest'],all=list(ms))
    counts = {g:[sum(ms[k]['passes'][n] is True for k in keys) for n in DIGITS] for g,keys in groups.items()}
    best, = re.findall(r'best score: [^ ]+ @ (\d+)',raw)
    obs = [json.loads(l.split(' ',1)[1]) for l in rows if l.startswith('NATIVEACT_MSE ')]
    epochs = len(obs)//2
    assert [(i//2,('train','valid')[i%2]) for i in range(epochs*2)]==[(r['epoch'],r['split']) for r in obs]
    h = Decimal('.0000005')
    for r in obs:
        reference = a0['recorded_mse']
        if r['epoch']>=len(reference):
            r.update(a0_rounded=None, verdict={n:'UNKNOWN' for n in DIGITS})
            continue
        v = reference[r['epoch']][('train','valid').index(r['split'])]
        lo,hi = Decimal(v)-h,Decimal(v)+h
        r.update(a0_rounded=v,a0_interval=[str(lo),str(hi)], verdict={})
        for n in DIGITS:
            x,y,z = (token(t,n) for t in (r['mse'],lo,hi))
            r['verdict'][n] = ('UNKNOWN' if n>6 else 'PASS' if x==y==z else
                               'FAIL' if not Decimal(y)<=Decimal(x)<=Decimal(z) else 'UNKNOWN')
    phase = {kind+'_mse':epochs==a0['epochs'] and all(r['verdict'][4]=='PASS' for r in obs if r['split']==kind) for kind in ('train','valid')}
    phase.update(natural_epochs=epochs==a0['epochs'],natural_best=int(best)==a0['best_epoch'])
    phase.update({k:ms[k]['passes'][4] for k in groups['signal']})
    answer = dict(recorder=receipt['id'],receipt=receipt,epochs=epochs,best_epoch=int(best),counts=counts,
                  reference=ref['id'],metrics=ms,trajectory=obs,phase1=phase,phase1_count=sum(v is True for v in phase.values()),
                  queue_wait_seconds=lease['queue_wait_seconds'],qrun_seconds=receipt['seconds'],
                  leased_task_seconds=run['task_seconds'],fifo_ticket=lease['ticket'])
    (HERE/'scores.json').write_text(json.dumps(answer,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:answer[k] for k in ('recorder','epochs','best_epoch','counts','phase1','phase1_count','qrun_seconds','fifo_ticket')},ensure_ascii=False))

if __name__=='__main__':
    main()
