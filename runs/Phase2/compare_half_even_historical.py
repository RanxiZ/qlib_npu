# coding: utf-8
from pathlib import Path
import json
from decimal import Decimal as D,ROUND_HALF_EVEN as R
r=Path(__file__).resolve().parent;p=r.parent
ref=json.loads((p/'NativeQualification/reference.json').read_text())['metrics'];phase=json.loads((p/'Trajectory-01/scores.json').read_text())['candidates'];out={}
for n in ['JointProjection','GSPEC-03','GSPEC-16']:
 raw=json.loads((p/n/'result.json').read_text());m=raw['metrics'];counts=[[0]*5 for _ in range(3)];rows={}
 for k,v in ref.items():
  a,b=D(v),D(m[k]);q=D('.0001');target=a.quantize(q,rounding=R);passes=[a.quantize(D(1).scaleb(-d),rounding=R)==b.quantize(D(1).scaleb(-d),rounding=R) for d in range(4,9)]
  rows[k]={'reference':str(a),'value':str(b),'signed_error':str(b-a),'absolute_error':str(abs(b-a)),'relative_error':str(abs((b-a)/a)),'target4_low':str(target-q/2),'target4_high':str(target+q/2),'distance4':str(max(D(0),abs(b-target)-q/2)),'passes':passes}
  for i,ok in enumerate(passes):counts[0][i]+=ok;counts[1+int(k.startswith('1day.'))][i]+=ok
 out[n]={'recorder':raw['recorder'],'phase1_confirmed':phase[n]['phase1_confirmed'],'seconds':phase[n]['seconds'],'counts':counts,'metrics':rows,'daily_return_summary':{}}
 for c in ['without','with']:
  key=f'1day.excess_return_{c}_cost.';mean,std=D(m[key+'mean']),D(m[key+'std']);out[n]['daily_return_summary'][c]={'mean':str(mean),'std':str(std),'mean_signed_error':str(mean-D(ref[key+'mean'])),'std_signed_error':str(std-D(ref[key+'std']))}
 out[n]['daily_return_summary']['mean_cost']=str(D(m['1day.excess_return_without_cost.mean'])-D(m['1day.excess_return_with_cost.mean']))
(r/'comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
lines=['# 第二阶段底座裁决','','第一阶段八类要求继续冻结。仅复用三个现有完整运行，新增训练0、预测0、回测0、A100操作0。评分均Decimal ROUND_HALF_EVEN，不拼接结果。','','选择GSPEC-16自然最佳checkpoint作为下一项纯生产推理修复的优先研究权重，保留D为已冻结训练/信号主底座。GSPEC-16四项失败距离均小于D及JointProjection，且保持全部四位已通过集合、训练轨迹和自然轮次；因此当前并非按六位通过数选择。此选择不修改任何现有正式运行的成绩，也不将不同权重拼成一个模型。','','|完整候选|第一阶段|全部四至八位|信号|回测|完整秒|','|---|---|---|---|---|---:|']
for n,v in out.items():lines.append(f"|{n}|通过|{'/'.join(map(str,v['counts'][0]))}|{'/'.join(map(str,v['counts'][1]))}|{'/'.join(map(str,v['counts'][2]))}|{float(v['seconds']):.3f}|")
lines+=['','## 四项失败距离','','|指标|JointProjection|D|GSPEC-16|GSPEC-16相对D|','|---|---:|---:|---:|---:|']
for k,v in out['GSPEC-03']['metrics'].items():
 if not v['passes'][0]:
  a=D(v['distance4']);b=D(out['GSPEC-16']['metrics'][k]['distance4']);lines.append(f"|{k}|{out['JointProjection']['metrics'][k]['distance4']}|{a}|{b}|{(b/a-1)*100:.2f}%|")
lines+=['','## 已有毛收益及波动摘要','','|候选|毛超额日均|净超额日均|毛收益标准差|净收益标准差|平均费用|','|---|---:|---:|---:|---:|---:|']
for n,v in out.items():
 d=v['daily_return_summary'];lines.append(f"|{n}|{d['without']['mean']}|{d['with']['mean']}|{d['without']['std']}|{d['with']['std']}|{d['mean_cost']}|")
lines+=['','此处只复用已归档风险统计，不新增季度、日期或持仓调查。三个候选没有形成完整A0逐日收益配对，统计改善不能证明交易路径匹配。GSPEC-16共同毛净均值及波动同时更接近参考，但四项仍未过目标区间；不据此改业务统计或预测。','','## 已冻结计算规范','','JointProjection：两层投影前向HF32许可，层退出恢复关闭；训练/评估/验证/生产一致。D：仅第0层整段输入投影关闭，其余三处许可；各阶段一致。GSPEC-16：真实训练用D投影加成熟融合cell，评估/验证/自然选模/生产保持D。前两者约400.795/447.031秒，后者368.526秒；负载未受控，不能将差额完全归因机制，也不能据一次观测证明稳定性能。','','## 下一可执行修复与权限','','当前没有尚未覆盖且证据足够的唯一新生产修复，新增修复代码为0。FusedGates、Addmv、批量、隐藏态表达式及HF32组合均不重开。ALSTM最新融合训练结果不支持机械复用新配置。不能为推进速度制造一个无依据的新候选。','','具体剩余证据缺口：最终读出层原生生产实际乘加规范尚无独立绑定证据，但Addmv已完整反证，不能仅改变同一读出入口再次运行；其余投影差异只有许可和分派证据，缺少能指导一个实质不同成熟算子修复的实际规范。只有新技术证据能定义不同计算机制才提出候选及必要固定权重验证，不申请泛化trace或重复A100诊断。现阶段未消耗任何新验证预算，也未动用B条件性授权。GSPEC-16为下一新机制的首选权重，实施前冻结并检查四项信号四位，训练修改则重新检查八类要求。']
(r/'decision.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[6:20]))
