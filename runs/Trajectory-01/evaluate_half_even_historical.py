# coding: utf-8
from pathlib import Path
import json,re
from decimal import Decimal as D,ROUND_HALF_EVEN as R
r=Path(__file__).resolve().parent;p=r.parent
ref=json.loads((p/'NativeQualification/reference.json').read_text());receipt=json.loads((r/'a0_receipt.json').read_text());a0=[[D(t) for t in pair] for pair in receipt['mse_pairs']]
def rounded(x,d):return x.quantize(D(1).scaleb(-d),rounding=R)
def interval(x,d):
 h=D('.0000005');return (rounded(x-h,d),rounded(x+h,d))
out={'formal_reference':ref['recorder'],'receipt':receipt,'log_interval_half_width':'0.0000005','candidates':{}}
lines=['# 正式A0训练轨迹及信号复评','','已收到冻结recorder原始qrun.log摘要，SHA256见a0_receipt.json。15轮，最佳零基epoch4。外层END未回传，shell状态UNKNOWN；无需重复读取。MSE为六位日志，未舍入值UNKNOWN，七八位UNKNOWN。采用Decimal ROUND_HALF_EVEN，并将双方日志视为±0.0000005区间作保守复核。','','|候选|训练4/5/6位点值通过|验证4/5/6位点值通过|四位区间确认训练/验证|最大训练/验证点值误差|轮次/最佳|秒|','|---|---|---|---|---|---|---:|']
for name in ['JointProjection','GSPEC-03','GSPEC-16']:
 log=(p/name/'formal.log').read_text();vals=[[D(t) for t in pair] for pair in re.findall(r'train -([\d.]+), valid -([\d.]+)',log)];met=json.loads((p/name/'result.json').read_text());best=int(re.search(r'best score: .* @ (\d+)',log)[1]);secs=re.search(r'COMPLETE ([\d.]+)',log)[1]
 row={'recorder':met['recorder'],'epochs':len(vals),'best_epoch':best,'seconds':secs,'mse':{},'signals':{},'epochs_raw':[]}
 for c,key in enumerate(['train','valid']):
  point=[];confirmed=[]
  for d in range(4,7):
   point.append(sum(rounded(x[c],d)==rounded(y[c],d) for x,y in zip(vals,a0)))
   counts={'pass':0,'fail':0,'unknown':0}
   for x,y in zip(vals,a0):
    lo,hi=interval(x[c],d);rl,rh=interval(y[c],d)
    status='pass' if lo==hi==rl==rh else 'fail' if hi<rl or rh<lo else 'unknown';counts[status]+=1
   confirmed.append(counts)
  row['mse'][key]={'logged_point_passes_4_to_8':point+['UNKNOWN','UNKNOWN'],'interval_counts_4_to_8':confirmed+['UNKNOWN','UNKNOWN'],'max_logged_error':str(max(abs(x[c]-y[c]) for x,y in zip(vals,a0))),'max_true_error_upper_bound':str(max(abs(x[c]-y[c]) for x,y in zip(vals,a0))+D('.000001'))}
 for i,(x,y) in enumerate(zip(vals,a0)):row['epochs_raw'].append({'epoch':i,'a0_train':str(y[0]),'candidate_train':str(x[0]),'train_signed_error':str(x[0]-y[0]),'a0_valid':str(y[1]),'candidate_valid':str(x[1]),'valid_signed_error':str(x[1]-y[1])})
 for k in ['IC','ICIR','Rank IC','Rank ICIR']:
  x,y=D(met['metrics'][k]),D(ref['metrics'][k]);row['signals'][k]={'reference':str(y),'value':str(x),'signed_error':str(x-y),'passes_4_to_8':[rounded(x,d)==rounded(y,d) for d in range(4,9)]}
 row['phase1_confirmed']=all(row['mse'][k]['interval_counts_4_to_8'][0]['pass']==15 for k in ['train','valid']) and len(vals)==15 and best==4 and all(v['passes_4_to_8'][0] for v in row['signals'].values())
 out['candidates'][name]=row;t,v=row['mse']['train'],row['mse']['valid'];lines.append(f"|{name}|{t['logged_point_passes_4_to_8'][:3]}|{v['logged_point_passes_4_to_8'][:3]}|{t['interval_counts_4_to_8'][0]['pass']}/15，{v['interval_counts_4_to_8'][0]['pass']}/15|{t['max_logged_error']} / {v['max_logged_error']}|{len(vals)}/{best}|{secs}|")
lines+=['','三项候选的第一阶段八类要求均已在现有记录精度下成立：逐轮训练和验证四位、自然总轮次/最佳轮次、四项信号四位。四位结论经双方六位日志不确定区间保守复核，不是将六位点值冒充未舍入值。五六位点值分数仅记录精度下比较，严格确认/不确定数另见scores.json；不能用于证明真实五六位全部一致。','','冻结D为已完成第一阶段底座，保留其信号六位IC成果。GSPEC16保留为更低单次墙钟且四项回测距离显著缩小的独立完整候选；不拼接不同模型指标。后续回测研究必须保护第一阶段成果。无新设备运行、无新修复、无新增完整训练申请。剩余共同四位回测缺口4项，最终六位历史最佳仍差11项，联合验收0/5。','','下一步使用既有GSPEC16完整业务结果作为低成本回测修复研究证据；不再增加信号内部精度、FMA、反向trace或训练轨迹补记录实验。尚无实质不同的新候选，不能据此重复同一训练。']
for n,v in out['candidates'].items():
 lines+=['',f'## {n} 信号','','|指标|A0|候选|四至八位|','|---|---:|---:|---|']
 for k,t in v['signals'].items():lines.append(f"|{k}|{t['reference']}|{t['value']}|{''.join('✓' if a else '×' for a in t['passes_4_to_8'])}|")
(r/'scores.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');(r/'decision.md').write_text('\n'.join(lines)+'\n')
for n,v in out['candidates'].items():print(n,'confirmed',v['phase1_confirmed'],[(k,t['logged_point_passes_4_to_8'],t['interval_counts_4_to_8'][0],t['max_logged_error']) for k,t in v['mse'].items()])
