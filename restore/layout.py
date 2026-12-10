"""Source-only historical path reconstruction. No build or device execution."""
from pathlib import Path
import sys,hashlib,json,shutil
r=Path(__file__).resolve().parents[1];root=Path(sys.argv[1]);mapping=[]
def add(src,dest):
 p=r/src
 if p.is_dir():
  for f in p.rglob('*'):
   if f.is_file():mapping.append((str(f.relative_to(r)),str(Path(dest)/f.relative_to(p))))
 else:mapping.append((src,dest))
base='fullcompat_effective_20261201_v1';fix='fullcompat_queue_fix_20261201';native='native_bias.cILeeL/share_native_act_v2.Q4bNbi';v='runs/GRU-FullCompatibility-V1';a='runs/AlignedGRUCell/cannbot_native/native_act_v2'
add('restore/npu.yaml','GRU-N01_qf3bn2t1/npu.yaml');add('restore/native_act_v2',native)
for name in ['GRU_NPU.py','npu_rnn.py']:add('source/qlib/contrib/model/'+name,base+'/frozen_qlib/'+name)
for name in ['candidate.py','effective_vjp.py']:add(v+'/integration/'+name,base+'/'+name)
add('runs/Acceleration/candidates.py',base+'/candidates.py');add('runs/Acceleration/candidates.py','gspec16_trainonly/candidates.py')
add('runs/GSPEC-16/formal.py','gspec16_trainonly/formal.py')
add(a+'/controlled_sequence/real_sequence.py',base+'/real_sequence.py');add(a+'/native_bias/real_steps.py',base+'/real_steps.py');add(a+'/native_bias',base+'/native_bias')
add(a+'/layered_vjp/l1_dw_rna.py',base+'/l1_dw_rna.py');add(v+'/qrun_request/run.py','fullcompat_v1_qrun_20261202/run.py')
add(v+'/cannbot_queue_fix/implementation',fix)
# Latest corrected worker overrides the historical failed None-setter draft.
mapping=[(s,d) for s,d in mapping if s!=v+'/cannbot_queue_fix/implementation/queue_worker.py']
add(v+'/cannbot_queue_fix/worker_correction/queue_worker.py',fix+'/queue_worker.py')
for src,dest in mapping:
 f=r/src;t=root/dest
 if not f.is_file():raise FileNotFoundError(f)
 if t.exists() and t.read_bytes()!=f.read_bytes():raise RuntimeError('existing target differs: '+str(t))
for src,dest in mapping:
 t=root/dest;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(r/src,t)
(root/'LAYOUT_MANIFEST.json').write_text(json.dumps({dest:hashlib.sha256((r/src).read_bytes()).hexdigest() for src,dest in mapping},indent=2)+'\n')
print('source files mapped',len(mapping),'no build/device/run')
