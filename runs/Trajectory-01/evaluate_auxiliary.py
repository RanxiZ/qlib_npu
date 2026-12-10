# coding: utf-8
import json,re
from pathlib import Path
from decimal import Decimal as D, ROUND_HALF_EVEN as R
r=Path(__file__).resolve().parent;p=r.parent
ref=json.loads((p/'NativeQualification/reference.json').read_text())
aux=[]
for line in (p/'P2-02/a100_recovery.txt').read_text().splitlines():
 m=re.match(r'^(\d+) .* (-0\.\d+) (-0\.\d+)',line)
 if m:aux.append([D(m[2][1:]),D(m[3][1:])])
assert len(aux)==15
out={'formal_reference':ref['recorder'],'formal_epoch_mse':'UNKNOWN: local original epoch values not archived','auxiliary_reference':'P2-02/a100_recovery.txt audit replay, not formal recorder trajectory','candidates':{}}
for name in ['JointProjection','GSPEC-03','GSPEC-16']:
 log=(p/name/'formal.log').read_text();a=[list(map(D,x)) for x in re.findall(r'train -([\d.]+), valid -([\d.]+)',log)]
 met=json.loads((p/name/'result.json').read_text());best=int(re.search(r'best score: .* @ (\d+)',log)[1]);seconds=re.search(r'COMPLETE ([\d.]+)',log)[1]
 row=dict(recorder=met['recorder'],epochs=len(a),best_epoch=best,seconds=seconds,formal_mse_counts=['UNKNOWN']*5,logged_decimals=6,raw_mse_unrounded='UNKNOWN',epoch_rows=[],auxiliary_counts={},signals={})
 for i,(x,y) in enumerate(zip(a,aux)):
  row['epoch_rows'].append(dict(epoch=i,train=str(x[0]),valid=str(x[1]),auxiliary_train=str(y[0]),auxiliary_valid=str(y[1]),train_error=str(x[0]-y[0]),valid_error=str(x[1]-y[1])))
 for c,key in enumerate(['train','valid']):
  row['auxiliary_counts'][key]=[sum(x[c].quantize(D(1).scaleb(-d),rounding=R)==y[c].quantize(D(1).scaleb(-d),rounding=R) for x,y in zip(a,aux)) for d in range(4,7)]+['UNKNOWN','UNKNOWN']
  row[key+'_max_logged_error_vs_auxiliary']=str(max(abs(x[c]-y[c]) for x,y in zip(a,aux)))
 for k in ['IC','ICIR','Rank IC','Rank ICIR']:
  x,y=D(met['metrics'][k]),D(ref['metrics'][k]);q=D('.0001');row['signals'][k]=dict(reference=str(y),value=str(x),error=str(x-y),distance4=str(max(D(0),abs(x-y.quantize(q,rounding=R))-q/2)),passes=[x.quantize(D(1).scaleb(-d),rounding=R)==y.quantize(D(1).scaleb(-d),rounding=R) for d in range(4,9)])
 out['candidates'][name]=row
(r/'scores.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
lines=['# 训练轨迹与信号优先复评','','正式A0自然15轮、最佳零基4；三项近期完整候选均匹配该自然轮次，且信号四位4/4。正式A0逐轮MSE本地缺失，第一阶段暂不能冻结为完成。历史审计重放不能冒充冻结recorder原始逐轮轨迹。近期候选日志仅六位，不能据此证明七八位或输出未舍入原值。','','|候选|训练对辅助轨迹4/5/6位|验证对辅助轨迹4/5/6位|总轮/最佳|秒|','|---|---|---|---|---:|']
for n,v in out['candidates'].items():lines.append(f"|{n}|{v['auxiliary_counts']['train'][:3]}|{v['auxiliary_counts']['valid'][:3]}|{v['epochs']}/{v['best_epoch']}|{v['seconds']}|")
lines+=['','表内MSE为六位日志点值与审计重放比较，非正式A0验收。最大日志点值误差与逐轮全部数值见scores.json。N01原完整日志及早期outer_fp32的正式轨迹身份未补齐，保留UNKNOWN，不重跑。','','暂保留D（GSPEC-03）为训练/信号阶段底座：自然轮次匹配，信号4/3/1/0/0。新GSPEC-16信号4/3/0/0/0，五位Rank ICIR改善而ICIR退化，暂无证据证明训练轨迹整体优于D。GSPEC-16四项回测距离显著缩小的完整成果独立保留，不因新优先级丢弃。正式业务D及原JointProjection全部保留，不拼接。','','下一步不是新增训练或底层修复，而是申请只读提取冻结A0已有逐轮记录；若存在原始指标文件优先读取，否则只返回六位日志并保留精度限制。补齐后立即正式评分；若训练验证四位全部通过，即冻结第一阶段再恢复回测攻关。目前无新修复代码、无新增实验、无新训练申请。']
for n,v in out['candidates'].items():
 lines+=['',f'## {n} 信号','','|指标|A0|候选|四至八位|','|---|---:|---:|---|']
 for k,t in v['signals'].items():lines.append(f"|{k}|{t['reference']}|{t['value']}|{''.join('✓' if a else '×' for a in t['passes'])}|")
(r/'decision.md').write_text('\n'.join(lines)+'\n')
print('local trajectory reassessment saved')
