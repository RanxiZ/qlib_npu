# -*- coding: utf-8 -*-
"""Pair only human-returned compact A100 summaries; never transport tensors."""
from pathlib import Path
import json,math,sys
p=Path(__file__).resolve().parent;npu=json.loads((p/'probe.json').read_text());text=Path(sys.argv[1]).read_text()
actual={};identity=None;arms={}
for line in text.splitlines():
 if line.startswith('ACTUAL '):_,j,s=line.split(' ',2);actual[j]=json.loads(s)
 elif line.startswith('COMMON_IDENTITY '):identity=json.loads(line.split(' ',1)[1])
 elif line.startswith('COMMON_ARM '):_,name,s=line.split(' ',2);arms[name]=json.loads(s)
assert identity and {'softmax','weighted','readout'}.issubset(arms) and set(actual)=={'0','260800'}
hash_match={k:identity.get(k)==v for k,v in npu['common']['operand_sha'].items()};matched=all(hash_match.values());op_identity={k:all(hash_match[x] for x in keys) for k,keys in {'softmax':['S'],'weighted':['H','P'],'readout':['Z','W','b']}.items()};result={'same_operands':matched,'per_operand_hash_match':hash_match,'per_operator_identity':op_identity,'native_actual':actual,'scope':'controlled initial-state CPU diagnostic tensors; A100 native operator/layout; not natural-best cuDNN internal outputs','exit_status':0 if 'ALSTM_PRODUCTION_WITNESS_END status=0' in text else None,'comparisons':{},'additional_native_arms':{k:v for k,v in arms.items() if k not in ['softmax','weighted','readout']}}
if any(op_identity.values()):
 for size,row in npu['common']['arms'].items():
  result['comparisons'][size]={}
  for nk,ak in [('softmax','softmax'),('weighted_native','weighted'),('weighted_time_major','weighted'),('readout_native','readout')]:
   if not op_identity[ak]:
    result['comparisons'][size][nk]={'status':'UNKNOWN_INPUT_IDENTITY'};continue
   n=row[nk];a=arms[ak];x=n['coords_first800'];y=a['coords'];assert len(x)==len(y)==32
   d=[xx-yy for xx,yy in zip(x,y)];rms=math.sqrt(sum(v*v for v in d)/32);scale=math.sqrt(sum(v*v for v in y)/32)
   ref_match=npu['common']['reference_sha'][ak]==a['reference_sha']
   result['comparisons'][size][nk]={'paired_32_rms':rms,'paired_32_max':max(map(abs,d)),'paired_32_relative_rms':rms/scale if scale else None,'paired_32_signed':d,'reference_identity':ref_match,'whole_rms_bounds':[abs(n['rms']-a['rms']),n['rms']+a['rms']] if ref_match else None,'bound_scope':'NPU whole panel vs corresponding repeated A100800 controlled output; not measured whole production RMS'}
else:result['blocked']='None of the tested operators has matching complete operands; no paired arithmetic attribution or repeated input construction.'
result['layout_prototype_actual_output_changed']=npu['actual']['changed'];result['layout_candidate']='not promoted: actual NPU panel output identical; no full signal experiment from layout alone'
(p/'paired.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
