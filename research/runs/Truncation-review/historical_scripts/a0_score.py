"""Re-score archived outputs against the one authenticated A0 run, retaining run identities."""
import json
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

root = Path(__file__).resolve().parents[1]
archive = root/'runs/A0'
old = root.parent/'alstm/runs'
load = lambda p: json.loads(p.read_text())
rules = load(root/'acceptance.json')
keys = {k for members in rules['groups'].values() for k in members}
rows = []
def add(name, kind, record, timing, identity='verified'):
    metrics = record['metrics']
    assert set(metrics)==keys and all(Decimal(str(v)).is_finite() for v in metrics.values())
    rows.append(dict(name=name,kind=kind,id=record.get('id'),metrics=metrics,
                     seconds=record.get('seconds'),timing=timing,identity=identity))

for r in load(archive/'historical_npu.json'):
    original = r['id']=='33f01f4343fb4c32837fda02268e06ae'
    if original: r['seconds']=302.04
    add('原始 YAML 原生 NPU' if original else '历史 Alpha158 recorder','独立训练',r,
        '历史观测' if original else '未核实','verified' if original else '源码和运行身份待补证')
for path in sorted((old/'npu_formal').glob('run*/result.json')):
    r=load(path)
    add('原生设备路径 / B-NPU '+path.parent.name,'独立训练',r,
        '有效' if not (r['foreign'] or r['monitor_errors']) else '占用或监控异常')
joint=load(old/'ALSTM-PROTOCOL-02/joint.json')
add('B-NPU 采样审计','独立训练',dict(metrics={k:v['npu'] for k,v in joint['metrics'].items()},
    seconds=joint['npu_wall'],id=joint['npu_run']),'含采样审计')
pilot=root/'runs/C-Pilot'
for name,p,t in [('输出层梯度归约',root/'runs/candidate01.json','外部占用'),('C-Pilot NPU 首跑',pilot/'npu.json','外部占用'),('C-Pilot NPU 复现',pilot/'replication01/npu.json','有效')]:
    add(name,'独立训练',load(p),t)
abcd=load(old/'rank_abcd.json')
for name,metrics,rid in [('原生读出：B-NPU',abcd['metrics']['C'],joint['npu_run']),('B-NPU 权重 CPU FP64',abcd['metrics']['D'],joint['npu_run']),('C-Pilot 原生读出',load(pilot/'npu.json')['metrics'],load(pilot/'npu.json')['id']),('C-Pilot NPU 权重 CPU FP64',load(pilot/'npu_fp64.json')['metrics'],load(pilot/'npu.json')['id']),('C-Pilot 新线性读出',load(pilot/'readout_full.json')['metrics'],load(pilot/'npu.json')['id']),('C-Pilot FP64 分数转 FP32',load(pilot/'representation_npu.json')['cast_metrics'],load(pilot/'npu.json')['id']),('A100 第一层 CUDA FP64',load(root/'runs/lower_full.json')['metrics'],joint['a100_run'])]:
    add(name,'A100 诊断' if name.startswith('A100') else '固定权重',dict(metrics=metrics,id=rid),'无独立完整训练计时')
refpath=archive/'frozen_reference.json'
ref=None
if refpath.exists():
    reference=load(refpath)
    archived_id = rules.get('archived_unseeded_reference') or rules['formal_reference_id']
    assert reference['verified_native'] is True and reference['id']==archived_id and archived_id
    ref=reference['metrics']
    assert set(ref)==keys and all(Decimal(str(v)).is_finite() for v in ref.values())
def rounding(x,y,d):
    q=Decimal(1).scaleb(-d);left=x.quantize(q,rounding=ROUND_HALF_EVEN);right=y.quantize(q,rounding=ROUND_HALF_EVEN)
    return dict(candidate=str(left),A0=str(right),passed=left==right,candidate_to_A0=str(max(0,abs(x-right)-q/2)),A0_to_candidate=str(max(0,abs(y-left)-q/2)))
for row in rows:
    row['against_A0']=None
    if ref is None: continue
    detail={}
    for key in sorted(keys):
        x=Decimal(str(row['metrics'][key]));y=Decimal(str(ref[key]))
        detail[key]=dict(candidate=str(x),A0=str(y),signed=str(x-y),absolute=str(abs(x-y)),digits={d:rounding(x,y,d) for d in (6,7,8)})
    groups=dict(rules['groups'],overall=sorted(keys),model=rules['groups']['signal']+rules['groups']['model_backtest'])
    row['against_A0']=dict(metrics=detail,counts={g:[sum(detail[k]['digits'][d]['passed'] for k in names) for d in (6,7,8)] for g,names in groups.items()})
(archive/'inventory.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
table=['# ALSTM 对 A0 离线评价','', 'A0 待核实；空项表示缺少正式分母。' if ref is None else '历史无 seed A0 recorder 为 '+reference['id'],'','| NPU 候选或诊断 | recorder | 六位 | 七位 | 八位 | 模型相关 6/7/8 位 | 耗时（秒） | 性能口径 / 身份 |','|---|---|---:|---:|---:|---|---:|---|']
for row in rows:
    counts=row['against_A0']['counts'] if ref is not None else {}
    cells=[row['kind']+' · '+row['name'],row['id'],*counts.get('overall',['待核']*3),'/'.join(map(str,counts.get('model',['待核']))),row['seconds'] or '—',row['timing']+(' / '+row['identity'] if row['identity']!='verified' else '')]
    table.append('| '+' | '.join(map(str,cells))+' |')
(archive/'scorecard.md').write_text('\n'.join(table)+'\n')
