import json,re
from pathlib import Path
from decimal import Decimal as D
p=Path(__file__).resolve().parent
r=json.loads((p/'receipt.json').read_text())
s=json.loads((p/'scores.json').read_text())
q=(p/'qrun.log').read_text()
epochs=re.findall(r' - train (-?[\d.]+), valid (-?[\d.]+)',q)
best=re.findall(r'best score: ([^ ]+) @ (\d+)',q)
assert epochs and len(best)==1
orders=re.findall(r'^TRAIN_ORDER ([0-9a-f]{64})$',q,re.M)
frozen=json.loads((p.parent/'native_seed_20261123/frozen_reference.json').read_text())
expected=frozen['train_order_by_epoch']
print('TRAIN_ORDER',len(orders),sum(a==b for a,b in zip(orders,expected)))
device=(p/'device.txt').read_text()
samples=re.findall(r'^\|\s*0\s*\|\s*(\d+)\s*\|[^|]+\|\s*\d+\s*\|',device,re.M)
hbm=[int(n) for n in re.findall(r'(\d+)\s*/\s*131072',device)]
pid=re.search(r'\[(\d+):MainThread\]',q).group(1)
foreign=sorted(set(samples)-{pid})
peak=re.search(r'PEAK_BYTES (\d+)',q).group(1)
lines=['# ALSTM-NativeTrain-FirstInputHF32Infer','',f"Recorder `{r['id']}`，墙钟 {r['seconds']} 秒，最佳 epoch {best[0][1]}（从 0 起），共 {len(epochs)} 轮。",f"设备分配峰值 {peak} 字节，采样额外 PID 为 {foreign or '无'}，设备总 HBM 采样峰值 {max(hbm) if hbm else '未知'} MB。",f"训练及训练集评估共 {len(orders)} 个采样摘要，与冻结记录匹配 {sum(a==b for a,b in zip(orders,expected))} 个。",'','逐轮 MSE 取生产日志中负 MSE 分数的相反数，保留日志六位小数。','','|轮次|训练MSE|验证MSE|','|---:|---:|---:|']
for i,(a,b) in enumerate(epochs):lines.append(f'|{i}|{-D(a)}|{-D(b)}|')
mse_comparison={name:dict(rows=len(values),matched=sum(tuple(a)==tuple(b) for a,b in zip(values,epochs)),exact=len(values)==len(epochs) and all(tuple(a)==tuple(b) for a,b in zip(values,epochs))) for name,values in r['run10_mse'].items()}
lines.extend(['',f"run10 与本次具名参数指纹逐值比较：{r['fingerprint']==r['run10_fingerprint']}，最大坐标差 {max(r['parameter_deltas'].values())}。",f"run10 逐轮日志比较：{mse_comparison or '未找到原始逐轮日志'}。"])
print('REPRODUCTION',r['fingerprint']==r['run10_fingerprint'],max(r['parameter_deltas'].values()),mse_comparison)
lines+=['','|指标|冻结A100|run10|06C固定权重|TSPEC-02|MSPEC-09|有符号差|绝对差|相对差|六位区间距离|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,m in s['metrics'].items():
    row=[k,m['reference'],m['native'],m['fixed_weight']['raw'],m['tspec02']['raw'],*[m[key] for key in ('candidate','signed','absolute','relative','distance6')]]
    lines.append('|'+ '|'.join(map(str,row))+'|')
lines.extend(['','|对照|全部 4–8 位|模型 4–8 位|信号 4–8 位|回测 4–8 位|','|---|---|---|---|---|'])
for name,c in {'MSPEC-09':s['counts'],**s['comparisons']}.items():
    lines.append('|'+name+'|'+'|'.join('/'.join(map(str,c[g])) for g in ['all','model','signal','model_backtest'])+'|')
lines.extend(['','各档通过项变化','',json.dumps(s['changes_by_baseline'],ensure_ascii=False)])
(p/'report.md').write_text('\n'.join(lines)+'\n')
print('BEST',best,'EPOCHS',len(epochs),'PEAK',peak,'FOREIGN',foreign)
