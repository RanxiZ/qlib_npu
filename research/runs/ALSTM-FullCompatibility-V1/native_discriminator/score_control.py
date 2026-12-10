"""Review a future native text receipt; never promote controlled results to full GEMM."""
import json,sys
from pathlib import Path

def score(expected,observed,scope):
 rows=observed['rows']; selected=[r for r in expected['rows'] if r['kind']!='time']
 actual=[r for r in rows if r['kind']!='time']
 assert len(selected)==len(actual)==20
 counts={mode:dict(ih=0,hh=0) for mode in ['fp32','rne','rna']}
 for e,a in zip(selected,actual):
  assert a['coordinate']==e['coordinate'] and a['kind']==e['kind'],'Operand pairing mismatch'
  assert a['observed_db_hh']==a['exact_db_hh'] and a['observed_db_ih']==a['exact_db_ih'],'Known G not established'
  for mode in counts:
   for suffix in ['ih','hh']:counts[mode][suffix]+=a['observed_'+suffix]==e['predictions'][mode][suffix]
 applicable=bool(observed['carrier_valid'] and observed['l0_final_valid'] and scope['same_cudnn_associated_kernels'])
 return dict(status='CONTROLLED_ALSTM_L1_ONLY' if applicable else 'UNKNOWN_DISPATCH_OR_CARRIER',counts=counts,time_rows=[r for r in rows if r['kind']=='time'],limitations='No full cuDNN internal G or GEMM partition reconstruction; no epoch0..2 update proof')
if __name__=='__main__':
 events={}
 for line in Path(sys.argv[1]).read_text().splitlines():
  if line.startswith('RESULT '):
   _,kind,data=line.split(' ',2);events[kind]=json.loads(data)
 expected=json.loads(Path(__file__).with_name('expected_models.json').read_text())
 print(json.dumps(score(expected,events['controlled_dw'],events['controlled_scope_gate']),indent=2))
