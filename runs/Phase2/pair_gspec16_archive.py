"""Pair compact recorder summaries without opening model or daily data files."""
from decimal import Decimal as D
import json
from pathlib import Path

here = Path(__file__).resolve().parent
runs = here.parent

def receipt(name):
    lines = (here/name).read_text().splitlines()
    assert lines[0] == 'GRU_EVIDENCE_BEGIN' and lines[-1] == 'GRU_EVIDENCE_END'
    def rows(tag):
        return [line.removeprefix(tag+' ') for line in lines if line.startswith(tag+' ')]
    identity, = rows('IDENTITY')
    blocks = [json.loads(row, parse_float=D) for row in rows('BLOCK')]
    assert len(blocks) == 14 and sum(b['n'] for b in blocks) == 871
    return identity, blocks, rows('WITNESS')

a_ident, a_blocks, a_witness = receipt('a0_gspec16_evidence.log')
n_ident, n_blocks, n_witness = receipt('gspec16_archive_evidence.log')
n = json.loads(n_ident)
rid, identity_tail = a_ident.split(' ',1)
description, cal, bench = identity_tail.rsplit(' ',2)
assert rid == 'b4d9ae54eb4143b99a5f6449f3f05260' and description == 'archived native cuDNN prediction'
assert n['recorder'] == 'de447b0b0e1f415989dd434e26eaaba1' and n['calendar'] == cal
ref = json.loads((runs/'NativeQualification/reference.json').read_text())['metrics']
base = json.loads((runs/'GSPEC-16/result.json').read_text())['metrics']
blocks = []
for a,b in zip(a_blocks,n_blocks):
    span = {k:a[k] for k in ('first','last','n')}
    assert all(b[k]==v for k,v in span.items())
    blocks.append(dict(**span, members_match=a['members']==b['members'], order_keys_match=a['orders']==b['orders'],
         sum_delta={k:b['sums'][k]-a['sums'][k] for k in ('gross','net','cost')},
         square_delta={k:b['squares'][k]-a['squares'][k] for k in ('gross','net')}))
moments = {}
for token, cost in (('gross','without'),('net','with')):
    key = f'1day.excess_return_{cost}_cost.'
    m = []
    for summary, formal in ((a_blocks,ref),(n_blocks,base)):
        total = sum(x['sums'][token] for x in summary)
        squares = sum(x['squares'][token] for x in summary)
        mean = total/871
        std = ((squares-total*mean)/870).sqrt()
        assert abs(mean-D(formal[key+'mean'])) < D('1e-15')
        assert abs(std-D(formal[key+'std'])) < D('1e-15')
        m.append(dict(mean=mean,std=std))
    moments[token] = m
row, = a_witness
day, sig, prev, current, tail = row.split(' ',4)
parser = json.JSONDecoder(parse_float=D)
fills_a, end = parser.raw_decode(tail)
scores_a = json.loads(tail[end:].strip(), parse_float=D)
fill_n, = [x for x in map(lambda s:json.loads(s,parse_float=D),n_witness) if x['day']==day]
assert fill_n['signal_day']==sig
fills_n = fill_n['actual']
scores_n = {k:fill_n['score'][k] for k in scores_a}
witness = dict(day=day,signal_day=sig,prev_members_match=prev==fill_n['prev_members'],
               members_match=current==fill_n['members'],a0_scores=scores_a,gspec16_scores=scores_n,
               a0_only=[x for x in fills_a if x not in fills_n],gspec16_only=[x for x in fills_n if x not in fills_a],
               score_margin={k:s['SZ300142'][1]-s['SZ000876'][1] for k,s in [('A0',scores_a),('GSPEC-16',scores_n)]})
out = dict(recorder_a0=rid,recorder_gspec16=n['recorder'],calendar_match=True,benchmark_match=bench==n['bench_sha'],
           totals={k:sum(b['sum_delta'][k] for b in blocks) for k in ('gross','net','cost')},
           moments=moments,witness=witness,blocks=blocks)
(here/'gspec16_paired_evidence.json').write_text(json.dumps(out,default=str,indent=2)+'\n')
print(json.dumps(out,default=str,indent=2))
