"""Offline score of this candidate's explicitly approved textual receipt."""
import argparse,json,sys,re
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--receipt',type=Path,required=True); p.add_argument('--log',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
root=Path(__file__).resolve().parents[7]
sys.path.insert(0,str(root))
from compare_raw import series
from raw_precision import read,metric_report
ref=read(root/'runs/native_seed_20261123/frozen_reference.json')
r=read(a.receipt); log=a.log.read_text()
assert ref['id']=='6a6385578a6b46b69c3ddfed80dcbd58'
assert 'COVERAGE ' in log and 'FIRST_UPDATE_VERIFIED FUSED_LAYERS' in log
assert set(r['series'])==set(ref['metrics']) and len(r['series'])==22
rows=series(ref['metrics'],{k:v[-1] for k,v in r['series'].items()})
obs=[json.loads(l.split(' ',1)[1]) for l in log.splitlines() if l.startswith('NATIVEACT_MSE ')]
assert [(x['epoch'],x['split']) for x in obs]==[(i//2,('train','valid')[i%2]) for i in range(len(obs))]
assert len(obs)%2==0
best,=re.findall(r'best score: [^ ]+ @ (\d+)',log)
answer=dict(candidate='NativeAct-V2-L1InputRNA-TrainOnly',reference=ref['id'],recorder=r['id'],metrics=metric_report(rows),epochs=len(obs)//2,best_epoch=int(best),trajectory=obs,a100_epoch_mse='UNKNOWN: rounded archive is not original',qrun_seconds=r['seconds'],device_qualification='Requires separate FIFO receipt: matching lease/release, exit 0, no taint/timeout and verified device identity. This scorer alone does not qualify the run.')
with a.output.open('x') as f: json.dump(answer,f,ensure_ascii=False,indent=2)
print(json.dumps(answer,ensure_ascii=False))
