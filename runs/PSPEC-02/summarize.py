from pathlib import Path
import json
from decimal import Decimal as D, ROUND_HALF_EVEN
root=Path(__file__).resolve().parent
hist=json.loads((root.parent/'InferenceHF32/scores.json').read_text())
events={l.split(' ',1)[0]:json.loads(l.split(' ',1)[1]) for l in (root/'receipt.log').read_text().splitlines() if l.startswith(('pred ','days ','business ','metrics ','trace '))}
b=hist['fixed_weight']['metrics']
assert events['metrics'].keys()==b.keys() and len(b)==14
counts={g:[0]*5 for g in ('all','signal','backtest')}
rows=[]
for k,value in events['metrics'].items():
    x=D(value);a=D(b[k]['reference']);bits=[]
    for d in range(4,9):
        q=D(1).scaleb(-d);y=a.quantize(q,rounding=ROUND_HALF_EVEN)
        ok=x.quantize(q,rounding=ROUND_HALF_EVEN)==y
        counts['all'][d-4]+=ok;counts['backtest' if k.startswith('1day.') else 'signal'][d-4]+=ok;bits.append(str(int(ok)))
        if d==6:gap=max(D(0),abs(x-y)-q/2)
    rows.append('|'+ '|'.join((k,str(a),value,str(x-a),b[k]['absolute'],str(gap),' '.join(bits)))+'|')
(root/'results.md').write_text('# PSPEC-02 固定权重全量结果\n\n'+str(counts)+'\n\n|指标|A100 原值|本次原值|本次减 A100|历史 HF32 绝对误差|六位区间距离|四至八位通过|\n|---|---:|---:|---:|---:|---:|---|\n'+'\n'.join(rows)+'\n')
(root/'results.json').write_text(json.dumps(dict(counts=counts,**events),indent=2)+'\n')
print(counts)
