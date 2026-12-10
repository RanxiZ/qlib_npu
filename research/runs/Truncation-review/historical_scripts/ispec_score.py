from decimal import Decimal as D, ROUND_HALF_EVEN
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/'runs/ISPEC'
archive=root/'runs/native_seed_20261123'
load=lambda p:json.loads(p.read_text())
ref=load(archive/'frozen_reference.json')['metrics']
a=next(r for r in load(archive/'scores.json') if r['id'].startswith('714afbe7'))
groups=load(root/'acceptance.json')['groups']
groups={'全部':list(ref),'模型':groups['signal']+groups['model_backtest'],'信号':groups['signal'],'回测':groups['model_backtest']}
base={k:v['candidate'] for k,v in a['metrics'].items()}
lines=['# ALSTM 固定权重推理专项','','## 四至八位评分','', '|组别|全部|模型|信号|回测|推理秒|回测秒|','|---|---|---|---|---|---|---|']
detail=['','|组|指标|原值|A100 原值|有符号差|绝对误差变化（相对 A）|六位区间距离|通过位数|','|---|---|---|---|---|---|---|---|']
for name in 'ABC':
    receipt={} if name=='A' else load(out/(name+'.json'))
    vals=receipt.get('metrics',base)
    assert set(vals)==set(ref)
    counts={g:[0]*5 for g in groups}
    for k,v in vals.items():
        x,y=D(v),D(ref[k]); error=x-y; passed=[]
        for i,n in enumerate(range(4,9)):
            q=D(10)**-n
            target=y.quantize(q,rounding=ROUND_HALF_EVEN)
            if n==6: gap=max(D(0),abs(x-target)-q/2)
            if x.quantize(q,rounding=ROUND_HALF_EVEN)==target:
                passed.append(str(n))
                for g,keys in groups.items():counts[g][i]+=int(k in keys)
        detail.append('| '+' | '.join(map(str,[name,k,x,y,error,abs(error)-abs(D(base[k])-y),gap,','.join(passed) or '—']))+' |')
    lines.append('| '+' | '.join([name]+['/'.join(map(str,v)) for v in counts.values()]+[str(receipt.get(k,'未归档')) for k in ['seconds','backtest']])+' |')
(out/'report.md').write_text('\n'.join(lines+detail)+'\n')
