# coding: utf-8
from decimal import Decimal as D, ROUND_HALF_EVEN
import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
def read(file):
    return json.loads((here/file).read_text())

result = read('result.json')
history = read('../InferenceHF32/scores.json')
ref = read('../NativeQualification/reference.json')['metrics']
old = history['recorders']['efc23df0f2c44c52866d59c4c1f509c9']
o02 = history['recorders']['d7065267578a46d9bddc5517fe7b19ce']
pspec = read('../PSPEC-02/results.json')
log = (here/'formal.log').read_text()
sec, peak = re.search(r'^COMPLETE ([\d.]+) (\d+)',log,re.M).groups()
table = []
details = []
counts = {}
for name,values,t in [
    ('N01',{k:v['value'] for k,v in old['metrics'].items()},'377.617 s（中位数）'),
    ('O02',{k:v['value'] for k,v in o02['metrics'].items()},'392.52 s'),
    ('内部 HF32 推理',{k:v['value'] for k,v in history['fixed_weight']['metrics'].items()},'推理 0.821 s，回测 26.791 s'),
    ('PSPEC-02',pspec['metrics'],'推理 8.438 s，回测 26.359 s'),
    ('联合 HF32',result['metrics'],sec+' s')]:
    groups = [[0]*5 for _ in range(3)]
    for k,a in ref.items():
        x,a=D(values[k]),D(a)
        diff=x-a
        checks=[]
        for i in range(5):
            u=D(1).scaleb(-4-i)
            ok=x.quantize(u,rounding=ROUND_HALF_EVEN)==a.quantize(u,rounding=ROUND_HALF_EVEN)
            checks.append(str(int(ok)))
            for group in (0,1+int(k.startswith('1day.'))):
                groups[group][i]+=ok
        if name=='联合 HF32':
            dist=max(D(0),abs(x-a.quantize(D('.000001'),rounding=ROUND_HALF_EVEN))-D('.0000005'))
            details.append('|'+ '|'.join(map(str,[k,a,x,diff,abs(diff),abs(diff/a),dist,abs(diff)-D(old['metrics'][k]['absolute']),'/'.join(checks)]))+'|')
    counts[name]=groups
    table.append('|'+name+'|'+'|'.join('/'.join(map(str,g)) for g in groups)+'|'+t+'|')
epochs=re.findall(r'train -([\d.]+), valid -([\d.]+)',log)
report=['# GRU 联合 HF32 完整运行','',f"冻结参考 {history['reference']}，候选 recorder {result['recorder']}，seed 20261123。",'','|候选|全部 14 项（四至八位）|信号 4 项|回测 10 项|耗时|','|---|---|---|---|---|',*table,'','|指标|A100|候选|候选减参考|绝对误差|相对误差（绝对值）|六位区间距离|绝对误差较 N01 变化|四至八位通过|','|---|---:|---:|---:|---:|---:|---:|---:|---|',*details,'','|轮次（从 0 起）|训练 MSE|验证 MSE|','|---:|---:|---:|',*[f'|{i}|{x}|{y}|' for i,(x,y) in enumerate(epochs)],'',f'NPU 分配峰值 {peak} 字节。正式上限余量 {453.141-float(sec):.3f} 秒。底层 GEMM 实际乘积及累加精度 UNKNOWN。','',f"相对 N01，261207 个预测中 {result['prediction_changed']} 个发生变化，RMS {result['prediction_rms']}，最大绝对差 {result['prediction_max']}。871 个交易日内改变排名的样本共 {result['changed_rank_rows']} 个。各类变动天数 {result['changed_days']}。持仓按成分集合比较。逐日明细位于远端同目录 daily.csv。A0 缺少可逐日对照的业务明细。"]
(here/'full_results.md').write_text('\n'.join(report)+'\n')
print(table[-1],epochs)
