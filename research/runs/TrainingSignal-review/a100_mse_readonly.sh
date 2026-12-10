(
set -eu
echo ALSTM_TRAINING_ARCHIVE_BEGIN
trap 'echo "ALSTM_TRAINING_ARCHIVE_END status=$?"' EXIT
/usr/bin/python - <<'PYR'
import json,re,hashlib
from pathlib import Path
rid='6a6385578a6b46b69c3ddfed80dcbd58'
root=Path('/home/h60072769/alstm_phase2_evidence/native_seed_20261123')
records=[p for p in root.rglob(rid) if p.is_dir() and (p/'meta.yaml').is_file()]
logs=set()
for rec in records:
    store=next((p for p in rec.parents if p.name=='mlruns'),None)
    if store and (store.parent/'qrun.log').is_file(): logs.add((store.parent/'qrun.log').resolve())
assert len(logs)==1,('archive location UNKNOWN',list(map(str,logs)))
p=logs.pop();raw=p.read_bytes();text=raw.decode(errors='replace')
rows=re.findall(r' - train (-?[0-9.]+), valid (-?[0-9.]+)',text)
best=re.findall(r'best score: ([^ ]+) @ ([0-9]+)',text)
assert len(rows)==13 and len(best)==1 and int(best[0][1])==2,(len(rows),best)
print('A0_MSE_ARCHIVE',json.dumps(dict(id=rid,path=str(p),log_sha256=hashlib.sha256(raw).hexdigest(),epochs=len(rows),best_epoch=int(best[0][1]),recorded_mse=[[a.lstrip('-'),b.lstrip('-')] for a,b in rows],scope='existing log only; unrounded MSE UNKNOWN'),separators=(',',':')))
PYR
)
