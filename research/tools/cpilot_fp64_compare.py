"""Reconstruct paired candidate daily Rank IC from the frozen same-side day order."""
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev

from cpilot_compare import compare, root, trial

def load(path):
    return json.loads(path.read_text())

frozen = load(root.parent/'alstm/runs/rank_abcd.json')
metrics = {}
days = {}
for side, prod, ref in [('a100','A','B'),('npu','C','D')]:
    captured = load(trial/f'{side}_fp64.json')
    for key, code in [('production',prod),('fp64',ref)]:
        record = captured if key=='fp64' else load(trial/f'{side}.json')
        delta = captured[f'delta_from_frozen_{side}'][key]
        values = list(frozen['days'][prod])
        assert len(values)==871 and len({i for i,_ in delta})==len(delta)
        for i,v in delta:
            assert 0<=i<len(values) and values[i]!=v
            values[i]=v
        m=record['metrics']
        assert abs(mean(values)-float(m['Rank IC']))<1e-14
        assert abs(stdev(values)-record['rank_sd'])<1e-14
        assert abs(mean(values)/stdev(values)-float(m['Rank ICIR']))<1e-14
        days[code],metrics[code]=values,m
    assert sum(x!=y for x,y in zip(days[prod],days[ref]))==captured['ric_days_changed']

def audit(ms,ds):
    result={}
    for left,right in ['AC','BC','AD','BD','AB','DC']:
        a,b=ds[left],ds[right]
        ma,mb=mean(a),mean(b)
        sa,sb=stdev(a),stdev(b)
        u=(ma-mb)*(.5/sa+.5/sb)
        v=(ma+mb)*.5*(1/sa-1/sb)
        item=compare(ms[left],ms[right])
        assert abs(u+v-float(item['metrics']['Rank ICIR']['left_minus_right']))<1e-14
        result[left+right]=dict(**item,changed_days=sum(x!=y for x,y in zip(a,b)),rank_ir_mean_component=u,rank_ir_sd_component=v)
    for metric in ['Rank IC','Rank ICIR']:
        def diff(pair):
            return Decimal(result[pair]['metrics'][metric]['left_minus_right'])
        assert diff('AC')==sum(diff(p) for p in ('AB','BD','DC'))
    return result

out={k:audit(ms,ds) for k,ms,ds in [('frozen_B',frozen['metrics'],frozen['days']),('C-Pilot',metrics,days)]}
(trial/'fp64_comparison.json').write_text(json.dumps(out,indent=2)+'\n')
for k,comparisons in out.items():
    for pair,r in comparisons.items():
        print(k,pair,r['counts']['overall'],r['counts']['model'],r['changed_days'],*[r['metrics'][m]['left_minus_right'] for m in ('Rank IC','Rank ICIR')],r['rank_ir_mean_component'],r['rank_ir_sd_component'])
