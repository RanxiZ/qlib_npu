# -*- coding: utf-8 -*-
from pathlib import Path
import sys,json
p=Path(__file__).resolve().parent;root=p.parents[1]
sys.path.insert(0,str(root/'tools'))
from formal_precision import metric,DIGITS
r=json.loads((p/'result.json').read_text());a0=json.loads((p.parent/'native_seed_20261123/frozen_reference.json').read_text())['metrics'];b=json.loads((p.parent/'MSPEC-16/receipt.json').read_text())['series']
metrics={k:metric(x,a0[k]) for k,x in r['metrics'].items()};baseline={k:metric(b[k][-1],a0[k]) for k in metrics}
counts=[sum(m['passes'][n] is True for m in metrics.values()) for n in DIGITS];changes={n:dict(added=[k for k in metrics if metrics[k]['passes'][n] is True and baseline[k]['passes'][n] is not True],lost=[k for k in metrics if metrics[k]['passes'][n] is not True and baseline[k]['passes'][n] is True]) for n in DIGITS}
score=dict(rule='Decimal ROUND_DOWN',counts=counts,baseline_counts=[sum(m['passes'][n] is True for m in baseline.values()) for n in DIGITS],changes=changes,metrics=metrics,baseline=baseline,scope='fixed-weight complete signal-only replay; no training/backtest; not formal independent first-stage acceptance')
(p/'scores.json').write_text(json.dumps(score,ensure_ascii=False,indent=2)+'\n')
print('COUNTS',counts,'CHANGES',changes)
lines=['# MSPEC16自然最佳权重：原生生产信号验证','',score['scope'],'','|信号|A0原值|16原推理|本次原生推理|4–8位|四位区间距离|','|---|---:|---:|---:|---|---:|']
for k,m in metrics.items():lines.append('|'+ '|'.join([k,m['reference'],baseline[k]['raw'],m['raw'],'/'.join('✓' if m['passes'][n] else '×' for n in DIGITS),m['targets'][4]['distance']])+'|')
lines+=['',f'信号四至八位：{counts}；原推理：{score["baseline_counts"]}。',f'预测{r["samples"]}个、{r["days"]}日。具名参数指纹{r["fingerprint"]}，参数未修改。',f'设备数据就绪后的预测计时{r["predict_seconds"]}秒；Python流程计时{r["total_seconds"]}秒；最终完整墙钟见seconds，不能作为完整qrun性能。峰值分配{r["peak_bytes"]}字节。',f'相对原预测变化{r["prediction_changed"]}个，MAE {r["prediction_mae"]}，RMS {r["prediction_rms"]}，最大差{r["prediction_max"]}。','原始完整预测、每日IC和RankIC留在HiDeVLab，不执行回测。']
(p/'report.md').write_text('\n'.join(lines)+'\n')
