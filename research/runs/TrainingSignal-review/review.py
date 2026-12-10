from pathlib import Path
from decimal import Decimal as D,ROUND_HALF_EVEN
import json,re
p=Path(__file__).resolve().parent;r=p.parent
load=lambda f:json.loads(f.read_text())
ref=load(r/'native_seed_20261123/frozen_reference.json');signal=['IC','ICIR','Rank IC','Rank ICIR']
quant=lambda v,n:D(v).quantize(D(1).scaleb(-n),rounding=ROUND_HALF_EVEN)
def rows(path):
 if not path.exists():return None
 return [[str(-D(a)),str(-D(b))] for a,b in re.findall(r' - train (-?[\d.]+), valid (-?[\d.]+)',path.read_text())] or None
def logmeta(path):
 if not path.exists():return None,None
 q=path.read_text();e=re.findall(r' - train (-?[\d.]+), valid (-?[\d.]+)',q);b=re.findall(r'best score: ([^ ]+) @ (\d+)',q)
 return len(e) or None,int(b[0][1]) if len(b)==1 else None
items=[];seen=set()
def add(name,rid,metrics,mse=None,epochs=None,best=None,seconds=None,source=None,scope=None):
 if rid in seen:return
 seen.add(rid)
 out=dict(name=name,id=rid,source=source,scope=scope,epochs=epochs,best_epoch=best,epochs_match=epochs==ref['epochs'] if epochs is not None else None,best_epoch_match=best==ref['best_zero'] if best is not None else None,seconds=seconds,recorded_mse=mse,unrounded_mse='UNKNOWN: original scalar logs unavailable beyond recorded digits',signals={})
 for k in signal:
  x,y=D(metrics[k]),D(ref['metrics'][k]);center=quant(y,4)
  out['signals'][k]=dict(raw=str(x),reference=str(y),signed=str(x-y),absolute=str(abs(x-y)),distance4=str(max(D(0),abs(x-center)-D('.00005'))),passed={n:quant(x,n)==quant(y,n) for n in range(4,9)})
 out['signal_counts']=[sum(out['signals'][k]['passed'][n] for k in signal) for n in range(4,9)]
 items.append(out)
for name in ['MSPEC-07','MSPEC-09','MSPEC-16','MSPEC-17','TSPEC-02']:
 v=load(r/name/'receipt.json');e,b=logmeta(r/name/'qrun.log')
 add(name,v['id'],{k:v['series'][k][-1] for k in signal},rows(r/name/'qrun.log'),e,b,v['seconds'],str(r/name/'qrun.log'),'seed20261123 complete candidate; initial-state assertions in execution entry')
v=load(r.parents[1]/'alstm/runs/npu_formal/run10/result.json')
mse=load(r/'MSPEC-09/receipt.json')['run10_mse']['qrun.log'];mse=[[str(-D(a)),str(-D(b))] for a,b in mse]
add('run10',v['id'],v['metrics'],mse,v['epochs'],int(v['best'][0]),v['seconds'],str(r/'MSPEC-09/receipt.json'),'run10 log extraction archived in MSPEC09 receipt')
for name,file in [('C-Pilot',r/'C-Pilot/npu.json'),('candidate01',r/'candidate01.json')]:
 v=load(file);add(name,v['id'],v['metrics'],None,v.get('epochs'),int(v['best'][0]) if v.get('best') else None,v.get('seconds'),str(file),'per-epoch log missing in current Mac archive')
for v in load(r/'native_seed_20261123/scores.json'):
 if v.get('kind')!='独立训练':continue
 vals={k:v['metrics'][k]['candidate'] for k in signal}
 add(v['name'],v['id'],vals,None,None,None,v.get('seconds'),str(r/'native_seed_20261123/scores.json'),v.get('identity','UNKNOWN'))
a0file=p/'a100_mse_archive.json';a0=load(a0file) if a0file.exists() else None
if a0:assert a0['id']==ref['id'] and a0['epochs']==ref['epochs'] and a0['best_epoch']==ref['best_zero']
base=next(v for v in items if v['name']=='MSPEC-07')['recorded_mse']
for item in items:
 m=item['recorded_mse'];item['mse_vs_A0']={};item['mse_vs_MSPEC07_recorded']={}
 for i,name in enumerate(['train','valid']):
  if m and a0 and len(m)==len(a0['recorded_mse']):
   pairs=[(D(x[i]),D(y[i])) for x,y in zip(m,a0['recorded_mse'])];errs=[x-y for x,y in pairs]
   item['mse_vs_A0'][name]=dict(recorded_pass_counts={n:sum(quant(x,n)==quant(y,n) for x,y in pairs) if n<=6 else None for n in range(4,9)},signed_errors=list(map(str,errs)),max_absolute=str(max(map(abs,errs))),scope='recorded six-decimal values only; seven/eight UNKNOWN; unrounded UNKNOWN')
  else:item['mse_vs_A0'][name]=dict(recorded_pass_counts={n:None for n in range(4,9)},signed_errors=None,max_absolute=None,scope='A0 per-epoch log absent or candidate log absent; UNKNOWN')
  if m and len(m)==len(base):
   pairs=[(D(x[i]),D(y[i])) for x,y in zip(m,base)];item['mse_vs_MSPEC07_recorded'][name]=dict(counts_4_6=[sum(quant(x,n)==quant(y,n) for x,y in pairs) for n in range(4,7)],max_absolute=str(max(abs(x-y) for x,y in pairs)),signed_errors=[str(x-y) for x,y in pairs],scope='NPU-to-NPU comparison, not A0 alignment')
def interval_counts(left,right,column):
 result=[]
 for n in range(4,7):
  counts=dict(passed=0,failed=0,unknown=0)
  for a,b in zip(left,right):
   x,y=D(a[column]),D(b[column]);h=D('.0000005')
   lo,hi=quant(x-h,n),quant(x+h,n);rl,rh=quant(y-h,n),quant(y+h,n)
   status='passed' if lo==hi==rl==rh else 'failed' if hi<rl or rh<lo else 'unknown'
   counts[status]+=1
  result.append(counts)
 return result+[None,None]
for item in items:
 m=item['recorded_mse']
 for i,name in enumerate(['train','valid']):
  item['mse_vs_A0'][name]['interval_counts_4_8']=interval_counts(m,a0['recorded_mse'],i) if m and a0 and len(m)==len(a0['recorded_mse']) else None
  if item['mse_vs_MSPEC07_recorded']:
   v=item['mse_vs_MSPEC07_recorded'][name];v['interval_counts_4_8']=interval_counts(m,base,i);v['true_error_upper_bound']=str(D(v['max_absolute'])+D('.000001'))
out=dict(reference=dict(id=ref['id'],epochs=ref['epochs'],best_epoch=ref['best_zero'],seconds=ref['seconds'],recorded_mse=a0['recorded_mse'] if a0 else None,source=str(r/'native_seed_20261123/frozen_reference.json')),priority='complete train/valid MSE, natural rounds, four signal metrics; business auxiliary',log_precision='six decimal per-epoch scores; 7/8 UNKNOWN; unrounded MSE UNKNOWN',items=items,provisional_base='MSPEC-07',decision='MSPEC07 retains strongest verified comparable complete signal result 3/4. A0 original log receipt is archived; per-epoch rounded-point and conservative interval results are reported separately. Preserve MSPEC09 business result; do not close any candidate solely due backtest regression.')
(p/'alignment.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
lines=['# 训练轨迹与信号复评','',out['decision'],'','A0：自然13轮，最佳epoch2。已接收原机qrun.log只读回执，外层退出0；SHA256与来源见a100_mse_archive.json。双方六位日志原样保留，不称未舍入原值，不证明七八位。','','|候选|ID|训练MSE对A0 4–8|验证MSE对A0 4–8|自然轮数/最佳epoch|信号4–8|秒|','|---|---|---|---|---|---|---|']
for v in items:lines.append('|'+ '|'.join([v['name'],v['id'],'/'.join(str(v['mse_vs_A0']['train']['recorded_pass_counts'][n]) if v['mse_vs_A0']['train']['recorded_pass_counts'][n] is not None else 'UNKNOWN' for n in range(4,9)),'/'.join(str(v['mse_vs_A0']['valid']['recorded_pass_counts'][n]) if v['mse_vs_A0']['valid']['recorded_pass_counts'][n] is not None else 'UNKNOWN' for n in range(4,9)),f"{v['epochs']}/{v['best_epoch']}",'/'.join(map(str,v['signal_counts'])),str(v['seconds'])])+'|')
lines+=['','## 主要完整候选的信号原值','|候选|信号|原值|A0|有符号差|四位区间距离|4–8位|','|---|---|---:|---:|---:|---:|---|']
for v in items[:8]:
 for k,m in v['signals'].items():lines.append('|'+ '|'.join([v['name'],k,m['raw'],m['reference'],m['signed'],m['distance4'],'/'.join('✓' if m['passed'][n] else '×' for n in range(4,9))])+'|')
lines+=['','## NPU轨迹相对MSPEC07（不等于A0对齐）','|候选|训练4/5/6通过数|训练最大差|验证4/5/6通过数|验证最大差|','|---|---|---:|---|---:|']
for v in items:
 if v['mse_vs_MSPEC07_recorded']:
  a,b=[v['mse_vs_MSPEC07_recorded'][n] for n in ['train','valid']];lines.append(f"|{v['name']}|{a['counts_4_6']}|{a['max_absolute']}|{b['counts_4_6']}|{b['max_absolute']}|")
lines+=['','双方六位日志按±0.0000005保守区间复核，明确区分点值通过与区间确认；具体确认/失败/UNKNOWN数量见alignment.json。已复用GRU Trajectory-01的保守复核方法，未将其模型数值用于ALSTM。','','第一阶段剩余由A0保守区间及四项信号共同决定，见下方确认表。无新设备运行，无新增训练；原始未舍入MSE及七八位UNKNOWN。']
lines+=['','## 对A0的逐轮MSE四位保守确认','|候选|训练确认/失败/不确定|验证确认/失败/不确定|训练最大点值误差|验证最大点值误差|','|---|---|---|---:|---:|']
for v in items:
 a,b=[v['mse_vs_A0'][n] for n in ['train','valid']]
 if a['interval_counts_4_8']:
  lines.append('|'+ '|'.join([v['name'],str(a['interval_counts_4_8'][0]),str(b['interval_counts_4_8'][0]),a['max_absolute'],b['max_absolute']])+'|')
  v['phase1_confirmed']=all(v['mse_vs_A0'][k]['interval_counts_4_8'][0]['passed']==ref['epochs'] for k in ['train','valid']) and v['epochs_match'] and v['best_epoch_match'] and v['signal_counts'][0]==4
 else:v['phase1_confirmed']=None
(p/'alignment.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
(p/'report.md').write_text('\n'.join(lines)+'\n')
for v in items[:8]:print(v['name'],v['signal_counts'],v['mse_vs_MSPEC07_recorded'])
