"""Offline evaluation of the single P04-Q1 receipt and scalar/metadata export."""
from pathlib import Path
from decimal import Decimal, ROUND_DOWN, localcontext
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
D = Decimal
DIGITS = range(4, 9)


def signature(value, places):
    with localcontext() as c:
        c.prec = 80
        t = D(value).quantize(D(1).scaleb(-places), rounding=ROUND_DOWN)
    return ('-' if t.is_signed() else '+', format(t, 'f'))


def interval_check(reference, candidate, places):
    if reference is None or candidate is None:
        return 'UNKNOWN'
    lo, hi = D(reference) - D('.0000005'), D(reference) + D('.0000005')
    a, z = signature(lo, places), signature(hi, places)
    got = signature(candidate, places)
    if a == z == got:
        return 'PASS'
    # MSE is nonnegative; interval image under truncation is monotone here.
    if D(got[1]) < D(a[1]) or D(got[1]) > D(z[1]):
        return 'FAIL'
    return 'UNKNOWN'


def error_interval(reference, candidate):
    if reference is None or candidate is None:
        return None
    lo, hi = D(reference) - D('.0000005'), D(reference) + D('.0000005')
    v = D(candidate)
    return {'min': str(max(D(0), lo - v, v - hi)), 'max': str(max(abs(v-lo), abs(v-hi)))}


def main():
    lines = (HERE / 'receipt.log').read_text().splitlines()
    events, stages = [], {}
    for line in lines:
        if line.startswith('P04_RESULT '):
            _, tag, value = line.split(' ', 2)
            stages.setdefault(tag, []).append(json.loads(value))
        elif line.startswith('{'):
            try:
                value = json.loads(line)
                if 'event' in value:
                    events.append(value)
            except json.JSONDecodeError:
                pass
    exported = json.loads((HERE / 'scalar_export.json').read_text()) if (HERE / 'scalar_export.json').exists() else {}
    target = exported.get('metrics', {})
    baseline = json.loads((ROOT / 'runs/RawValue-01/result.json').read_text())['GSPEC-16']['metrics']
    metrics, counts, protected = [], {str(n): 0 for n in DIGITS}, []
    group_counts = {g: {str(n): 0 for n in DIGITS} for g in ['signal', 'backtest']}
    changes = {g: {'improved': 0, 'worsened': 0, 'unchanged': 0, 'unknown': 0} for g in group_counts}
    for key, v in baseline.items():
        a, g, value = v['a100']['value'], v['npu']['value'], target.get(key)
        group = 'backtest' if key.startswith('1day.') else 'signal'
        checks = {str(n): 'UNKNOWN' if value is None else ('PASS' if signature(a,n)==signature(value,n) else 'FAIL') for n in DIGITS}
        oldchecks = {str(n): signature(a,n)==signature(g,n) for n in DIGITS}
        old_error = abs(D(g)-D(a))
        new_error = None if value is None else abs(D(value)-D(a))
        change = 'unknown' if new_error is None else ('improved' if new_error<old_error else 'worsened' if new_error>old_error else 'unchanged')
        changes[group][change] += 1
        for n in DIGITS:
            counts[str(n)] += checks[str(n)] == 'PASS'
            group_counts[group][str(n)] += checks[str(n)] == 'PASS'
            if oldchecks[str(n)] and checks[str(n)] != 'PASS':protected.append({'metric':key,'digits':n,'new_status':checks[str(n)]})
        metrics.append({'metric':key,'a100':a,'GSPEC16':g,'candidate':value,'GSPEC16_absolute_error':str(old_error),'absolute_error':None if new_error is None else str(new_error),'checks':checks,'change':change})
    a0=json.loads((ROOT/'runs/Trajectory-01/a0_receipt.json').read_text())['mse_pairs']
    gspec=re.findall(r'train -([\d.]+), valid -([\d.]+)',(ROOT/'runs/GSPEC-16/formal.log').read_text())
    raw={(x['epoch'],x['phase']):x for x in stages.get('epoch_raw',[])}
    actual_epochs=max((key[0]+1 for key in raw),default=0)
    trajectory=[]
    for epoch in range(max(len(a0),len(gspec),actual_epochs)):
        row={'epoch':epoch,'A100_logged_decimals':6,'GSPEC16_logged_decimals':6}
        for i,phase in enumerate(['train_eval','valid']):
            a=a0[epoch][i] if epoch<len(a0) else None
            g=gspec[epoch][i] if epoch<len(gspec) else None
            c=raw.get((epoch,phase),{}).get('loss')
            row[phase]={'A100_logged':a,'GSPEC16_logged':g,'candidate_raw':c,'absolute_error_A100':'UNKNOWN: reference rounded/missing','absolute_error_GSPEC16':'UNKNOWN: reference rounded/missing','A100_error_enclosing_interval':error_interval(a,c),'GSPEC16_error_enclosing_interval':error_interval(g,c),'checks_vs_A100':{str(n):interval_check(a,c,n) for n in DIGITS},'checks_vs_GSPEC16':{str(n):interval_check(g,c,n) for n in DIGITS}}
        trajectory.append(row)
    exit_event=next((x for x in events if x.get('event')=='task_exit'),{})
    complete=bool(stages.get('complete')) and exit_event.get('code')==0 and not exit_event.get('tainted') and len(target)==14
    result={'complete':complete,'status':'COMPLETE' if complete else 'INCOMPLETE','events':events,'completion':stages.get('complete',[]),'export':exported,'metrics':metrics,'counts':counts,'group_counts':group_counts,'changes':changes,'protected_regressions':protected,'trajectory':trajectory,'rule':'Decimal ROUND_DOWN; sign/integer retained; rounded6dec MSE closed +/-0.0000005 enclosure; UNKNOWN not pass','business_min6_pass':complete and counts['6']==14,'no_formal_promotion':True}
    (HERE/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    out=['# P04-Q1 single exploratory complete run','','Status: '+result['status'],'','|metric|A100 original|GSPEC16 original|candidate original|absolute error vsA100|4/5/6/7/8|change|','|---|---|---|---|---|---|---|']
    for x in metrics:out.append('|'+ '|'.join(str(x[k]) for k in ['metric','a100','GSPEC16','candidate','absolute_error'])+'|'+ '/'.join(x['checks'][str(n)] for n in DIGITS)+'|'+x['change']+'|')
    out+=['','Counts4/5/6/7/8: '+str(counts),'','Signal/backtest changes: '+str(changes),'','## Epoch MSE: A100/GSPEC are rounded6dec, candidate raw; actual pair absolute errors UNKNOWN','|epoch|A100train logged|GSPECtrain logged|candidate train raw|A100valid logged|GSPECvalid logged|candidate valid raw|train4/5/6/7/8|valid4/5/6/7/8|','|---|---|---|---|---|---|---|---|---|']
    for x in trajectory:
        tr,va=x['train_eval'],x['valid'];out.append('|'+ '|'.join(str(y) for y in [x['epoch'],tr['A100_logged'],tr['GSPEC16_logged'],tr['candidate_raw'],va['A100_logged'],va['GSPEC16_logged'],va['candidate_raw'],'/'.join(tr['checks_vs_A100'][str(n)] for n in DIGITS),'/'.join(va['checks_vs_A100'][str(n)] for n in DIGITS)])+'|')
    out+=['','Every epoch absolute-error enclosing interval is preserved in result.json; raw reference errors cannot be reconstructed from rounded logs.','', 'No performance/stability acceptance or formal baseline replacement is granted by this exploratory run.']
    (HERE/'comparison.md').write_text('\n'.join(out)+'\n')
    print(json.dumps({'status':result['status'],'counts':counts,'changes':changes,'completion':result['completion'],'exit':exit_event},ensure_ascii=False))


if __name__=='__main__':main()
