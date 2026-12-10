# coding: utf-8
"""Official decimal-prefix scoring. No model execution; archived decimal strings only."""
from decimal import Decimal as D, ROUND_DOWN,localcontext
from pathlib import Path
import json,re
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def trunc(v,n):
 x=D(str(v))
 if not x.is_finite():return None
 with localcontext() as ctx:
  ctx.prec=max(60,len(x.as_tuple().digits)+abs(x.adjusted())+n+5)
  return x.quantize(D(1).scaleb(-n),rounding=ROUND_DOWN)
def signature(v,n):
 x=trunc(v,n)
 return None if x is None else (x.is_signed(),format(x,'f'))
def aligned(a,b,n):
 try:
  x,y=signature(a,n),signature(b,n)
  return None if x is None or y is None else x==y
 except (ArithmeticError,ValueError,TypeError):return None
def target(a,n):
 x=D(str(a));t=trunc(x,n);q=D(1).scaleb(-n)
 if t is None:return None
 if x.is_signed():return dict(low=str(t-q),high=str(t),low_included=False,high_included=True,sign='negative')
 return dict(low=str(t),high=str(t+q),low_included=True,high_included=False,sign='positive')
def check(a,b,n):
 ok=aligned(a,b,n)
 if ok is None:return {'status':'UNKNOWN','pass':None}
 box=target(a,n);x=D(str(b));lo,hi=D(box['low']),D(box['high'])
 dist=max(D(0),lo-x,x-hi)
 return {'pass':ok,'target':box,'reference_prefix':format(trunc(a,n),'f'),'candidate_prefix':format(trunc(b,n),'f'),'distance':str(dist),'at_excluded_boundary':not ok and dist==0}
def interval_status(a,b,n):
 # Six decimal rounded logs imply a closed enclosing interval of half a last digit.
 # Conservative endpoints handle tie behavior without asserting unavailable raw values.
 if n>6:return 'unknown'
 h=D('.0000005');al,ah=D(a)-h,D(a)+h;bl,bh=D(b)-h,D(b)+h
 sa,ta=signature(al,n),signature(ah,n);sb,tb=signature(bl,n),signature(bh,n)
 if sa==ta==sb==tb:return 'pass'
 if trunc(ah,n)<trunc(bl,n) or trunc(bh,n)<trunc(al,n):return 'fail'
 return 'unknown'
def score_metrics(metrics,ref):
 rows={};counts={k:[0]*5 for k in ['all','model_related','signal','backtest']};unknown={k:[0]*5 for k in counts}
 for k,a in ref.items():
  b=metrics.get(k);checks={str(n):check(a,b,n) for n in range(4,9)}
  valid=b is not None and D(str(b)).is_finite()
  rows[k]={'reference':a,'value':b,'signed_error':str(D(str(b))-D(a)) if valid else None,'absolute_error':str(abs(D(str(b))-D(a))) if valid else None,'relative_error':str(abs((D(str(b))-D(a))/D(a))) if valid and D(a)!=0 else None,'checks':checks}
  groups=['all','model_related','backtest' if k.startswith('1day.') else 'signal']
  for i,n in enumerate(range(4,9)):
   for g in groups:
    counts[g][i]+=checks[str(n)]['pass'] is True;unknown[g][i]+=checks[str(n)]['pass'] is None
 return dict(counts=counts,unknown=unknown,metrics=rows,failed4=[k for k,v in rows.items() if v['checks']['4']['pass'] is False])
def main():
 ref=json.loads((ROOT/'runs/NativeQualification/reference.json').read_text())['metrics'];history=json.loads((ROOT/'runs/GSPEC-14/historical.json').read_text());runs={}
 for rid,v in history.items():
  m={k:x['value'] for k,x in v['audit']['metrics'].items()};runs[rid]=dict(name='historical',source='runs/GSPEC-14/historical.json',identity_scope=v['audit'].get('scope'),timing=v['audit'].get('timing'),**score_metrics(m,ref),trajectory='UNKNOWN: no same-recorder local epoch archive bound')
 receipt=json.loads((ROOT/'runs/Trajectory-01/a0_receipt.json').read_text());a0=receipt['mse_pairs']
 for name in ['JointProjection','GSPEC-03','GSPEC-16']:
  p=ROOT/'runs'/name;v=json.loads((p/'result.json').read_text());log=(p/'formal.log').read_text();pairs=re.findall(r'train -([\d.]+), valid -([\d.]+)',log);best=int(re.search(r'best score: .* @ (\d+)',log)[1]);seconds=re.search(r'COMPLETE ([\d.]+)',log)[1]
  trajectory={'reference_epochs':15,'reference_best_epoch':4,'epochs':len(pairs),'best_epoch':best,'logged_decimals':6,'unrounded_mse':'UNKNOWN','format':'%.6f (rounded nearest); enclosing interval +/-0.0000005','epoch_rows':[]}
  for c,key in enumerate(['train','valid']):
   statuses={str(n):[interval_status(a[c],b[c],n) for a,b in zip(a0,pairs)] for n in range(4,9)}
   trajectory[key]={str(n):{tag:statuses[str(n)].count(tag) for tag in ['pass','fail','unknown']} for n in range(4,9)}
   trajectory[key+'_max_logged_error']=str(max(abs(D(a[c])-D(b[c])) for a,b in zip(a0,pairs)))
  for i,(a,b) in enumerate(zip(a0,pairs)):trajectory['epoch_rows'].append(dict(epoch=i,reference_train=a[0],candidate_train=b[0],reference_valid=a[1],candidate_valid=b[1],train_signed_error=str(D(b[0])-D(a[0])),valid_signed_error=str(D(b[1])-D(a[1]))))
  s=score_metrics(v['metrics'],ref);phase=all(trajectory[k]['4']['pass']==15 for k in ['train','valid']) and len(pairs)==15 and best==4 and s['counts']['signal'][0]==4
  runs[v['recorder']]=dict(name=name,source=str(p.relative_to(ROOT)),timing=seconds,trajectory=trajectory,phase1_confirmed=phase,**s)
 diagnostics={}
 arms=json.loads((ROOT/'runs/GSPEC-04/scores.json').read_text())['metrics']
 for arm in ['A','B','C','D']:
  diagnostics['four_arm_'+arm]=score_metrics({k:v['arms'][arm]['raw'] for k,v in arms.items()},ref)
 acc=json.loads((ROOT/'runs/Acceleration/scores.json').read_text())
 for name,v in acc.items():
  diagnostics['Acceleration_'+name]=score_metrics({k:x['raw'] for k,x in v['scores'].items()},ref)
 out=dict(diagnostics=diagnostics,rule='Decimal ROUND_DOWN toward zero; sign and integer part included',reference='b4d9ae54eb4143b99a5f6449f3f05260',digits=list(range(4,9)),model_related_definition='all 14 GRU metrics = 4 signal + 10 model backtest',complete_runs=runs)
 (OUT/'scores.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 for rid,v in runs.items():print(v['name'],rid,v['counts']['all'],v['counts']['signal'],'phase1',v.get('phase1_confirmed','UNKNOWN'))
 for v in runs.values():
  if isinstance(v['trajectory'],dict):print(v['name'],v['trajectory']['train'],v['trajectory']['valid'])
if __name__=='__main__':main()
