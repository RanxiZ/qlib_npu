# -*- coding: utf-8 -*-
from pathlib import Path
from decimal import Decimal
import json,sys
from formal_precision import DIGITS,metric,mse,aligned,token,target,interval_status
root=Path(__file__).resolve().parents[1];runs=root/'runs';out=runs/'Truncation-review'
load=lambda p:json.loads(p.read_text())
ref=load(runs/'native_seed_20261123/frozen_reference.json');groups=load(root/'acceptance.json')['groups'].copy();groups.update(model=groups['signal']+groups['model_backtest'],all=list(ref['metrics']))
a0=load(runs/'TrainingSignal-review/a100_mse_archive.json');trajectories=load(runs/'TrainingSignal-review/alignment.json')['items'];by_id={r['id']:r for r in trajectories}
recovered=out/'recovered_training_logs.json'
if recovered.exists():
 for row in load(recovered):
  old=by_id.get(row['id'],{}).copy();old.update(row,source=row['path']);by_id[row['id']]=old
registry={}
def add(key,name,rid,values,scope,source,seconds=None):
    registry[key]=dict(name=name,id=rid,raw=values,scope=scope,source=str(source),seconds=seconds)
for r in load(runs/'native_seed_20261123/scores.json'):
    values={k:m['candidate'] for k,m in r['metrics'].items()}
    add(r['id'],r['name'],r['id'],values,r.get('kind','UNKNOWN')+'; '+r.get('identity','UNKNOWN'),runs/'native_seed_20261123/scores.json',r.get('seconds'))
for name in ['MSPEC-07','MSPEC-09','MSPEC-16','MSPEC-17','TSPEC-02']:
    p=runs/name/'receipt.json';r=load(p);add(r['id'],name,r['id'],{k:v[-1] for k,v in r['series'].items()},'independent_complete_seed20261123',p,r['seconds'])
for name,p in [('run10',root.parent/'alstm/runs/npu_formal/run10/result.json'),('C-Pilot',runs/'C-Pilot/npu.json'),('candidate01',runs/'candidate01.json')]:
    r=load(p);add(r['id'],name,r['id'],r['metrics'],'independent_complete',p,r['seconds'])
for name,file in [('MSPEC-06C','MSPEC-06/full_receipt.json'),('MSPEC-08C','MSPEC-08/receipt.json'),('MSPEC-15','MSPEC-15/receipt.json'),('ISPEC-B','ISPEC/B.json'),('ISPEC-C','ISPEC/C.json'),('lower_full','lower_full.json')]:
    p=runs/file;r=load(p);add('fixed:'+name,name,'fixed:'+name,r['metrics'],'fixed_weight_full_inference_not_independent_training',p,r.get('seconds',r.get('pred_seconds')))
results=[]
for key,r in registry.items():
    ms={k:metric(r['raw'].get(k),y) for k,y in ref['metrics'].items()}
    r['metrics']=ms;r.pop('raw');r['counts']={g:[sum(ms[k]['passes'][n] is True for k in keys) for n in DIGITS] for g,keys in groups.items()}
    r['unknown']={g:[sum(ms[k]['passes'][n] is None for k in keys) for n in DIGITS] for g,keys in groups.items()}
    r['failures']={n:[k for k in ref['metrics'] if ms[k]['passes'][n] is False] for n in DIGITS}
    tr=by_id.get(r['id']);r['trajectory_source']=tr['source'] if tr else None
    r['mse']={c:mse(tr['recorded_mse'] if tr else None,a0['recorded_mse'],i) for i,c in enumerate(['train','valid'])}
    r['epochs']=tr['epochs'] if tr else None;r['best_epoch']=tr['best_epoch'] if tr else None
    r['phase1_confirmed']=bool(tr and r['scope'].startswith('independent') and r['epochs']==a0['epochs'] and r['best_epoch']==a0['best_epoch'] and r['counts']['signal'][0]==4 and all(r['mse'][c]['counts'][4]['PASS']==13 for c in ['train','valid']))
    if r['phase1_confirmed']:r['phase1_status']='PASS'
    elif not r['scope'].startswith('independent'):r['phase1_status']='NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT'
    elif not tr or tr.get('recorded_mse') is None:r['phase1_status']='UNKNOWN_MISSING_TRAJECTORY'
    else:r['phase1_status']='FAIL' if r['counts']['signal'][0]<4 or any(r['mse'][c]['counts'][4]['FAIL']>0 for c in ['train','valid']) or r['epochs']!=13 or r['best_epoch']!=2 else 'UNKNOWN_INTERVAL'
    results.append(r)
results.sort(key=lambda x:(not x['phase1_confirmed'],-x['counts']['signal'][0],-x['counts']['all'][0],x['name']))
# Focused checks for the changed semantics; no device tests.
assert aligned('.32277822281099633','.3227357231726083',4)
assert aligned('-.083699','-.083692',4)
assert not aligned('-.083700','-.083692',4)
assert not aligned('-0.00001','0.00001',4)
assert aligned('1.2','1.2000',8)
assert aligned('NaN','1',4) is None
assert target('-.083692',4)['lower']=='-0.0837'
assert interval_status('1.030065','1.030049',4)=='PASS'
score=dict(rule='Decimal ROUND_DOWN toward zero, same sign/integer and first N fractional digits',digits=DIGITS,reference_id=ref['id'],MSE_rule='Both %.6f logs -> closed +/-0.0000005 over-approximation; only certain original-value truncation equality PASS; 7/8 UNKNOWN',reference_log=a0,groups=groups,runs=results)
(out/'scores.json').write_text(json.dumps(score,ensure_ascii=False,indent=2)+'\n')
lines=['# 正式截断规则重新验收','','唯一正式规则：Decimal ROUND_DOWN，向零截断；符号、整数与前N位小数一致。旧ROUND_HALF_EVEN结果仅历史。冻结A0原值不变，无新模型运行。','','|完整记录|范围|全部4–8|模型4–8|信号4–8|回测4–8|第一阶段|秒|','|---|---|---|---|---|---|---|---:|']
for r in results:lines.append('|'+ '|'.join([r['name'],r['scope'],'/'.join(map(str,r['counts']['all'])),'/'.join(map(str,r['counts']['model'])),'/'.join(map(str,r['counts']['signal'])),'/'.join(map(str,r['counts']['model_backtest'])),r['phase1_status'],str(r['seconds'])])+'|')
lines+=['','## 已有MSE曲线的保守确认','|候选|训练4–8 PASS|验证4–8 PASS|训练4–8 UNKNOWN|验证4–8 UNKNOWN|训练/验证最大日志误差|总轮次/最佳epoch|','|---|---|---|---|---|---|---|']
for r in results:
 if not r['trajectory_source'] or r['mse']['train']['status']!='ROUNDED_LOG_INTERVALS':continue
 a,b=[r['mse'][c] for c in ['train','valid']]
 lines.append('|'+ '|'.join([r['name'],str([a['counts'][n]['PASS'] for n in DIGITS]),str([b['counts'][n]['PASS'] for n in DIGITS]),str([a['counts'][n]['UNKNOWN'] for n in DIGITS]),str([b['counts'][n]['UNKNOWN'] for n in DIGITS]),a['max_logged_error']+'/'+b['max_logged_error'],str(r['epochs'])+'/'+str(r['best_epoch'])])+'|')
lines+=['','## 正式独立候选的四位失败指标及截断目标区间','|候选|指标|A0原值|候选原值|目标区间|距离|','|---|---|---:|---:|---|---:|']
for r in results:
 if r['name'] not in ['MSPEC-07','MSPEC-09','MSPEC-16','MSPEC-17','TSPEC-02','run10']:continue
 for k in r['failures'][4]:
  m=r['metrics'][k];t=m['targets'][4];interval=('[' if t['lower_closed'] else '(')+t['lower']+', '+t['upper']+(']' if t['upper_closed'] else ')')
  lines.append('|'+ '|'.join([r['name'],k,m['reference'],m['raw'],interval,t['distance']])+'|')
lines+=['','## 当前正式底座与剩余工作','','MSPEC07保留当前训练/信号主底座：训练四位13/13、验证12/13，四项信号4/4，自然13轮最佳epoch2。第一阶段尚未全部完成。唯一明确轨迹失败为epoch12：A0六位日志1.040233必截断1.0402，NPU日志1.040191必截断1.0401；候选可能原值距离目标区间为0.0000085至0.0000095。旧ICIR四位及epoch10缺口已消失，不再为其启动实验。','','MSPEC16为轨迹最佳对照（训练和验证四位均13/13），但信号只有2/4且441.70秒超过正式硬上限，不拼接为其他候选成果。MSPEC07/09/17等独立完整业务并列16/11/8/8/8，07模型8/3/0/0/0、信号4/2/0/0/0、回测4/1/0/0/0。旧09六位新增仅保留历史。ISPEC-C固定权重六位9/22不能当独立完整训练成绩。','','下一项必要工作只聚焦完整有效训练轨迹并保护四项信号。尚无已冻结新算术候选或新增运行预算；不做配置盲枚举、不调整特定轮次/股票/日期的数值。六项四位业务缺口为双口径年化收益、信息比率、最大回撤，继续归档作为辅助。']
(out/'report.md').write_text('\n'.join(lines)+'\n')
for r in results:
 if r['name'] in ['MSPEC-07','MSPEC-09','MSPEC-16','MSPEC-17','TSPEC-02','run10','C-Pilot','candidate01']:print(r['name'],r['counts'],'phase1',r['phase1_confirmed'], {c:r['mse'][c]['counts'] for c in ['train','valid']})
