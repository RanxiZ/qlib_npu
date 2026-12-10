(
set -eu
echo GRU_TRAJECTORY_BEGIN
trap 'rc=$?; echo "GRU_TRAJECTORY_END status=$rc"' EXIT
/usr/bin/python3 - <<'PY'
from pathlib import Path
import json,re,hashlib
root=Path('/tmp/gru_a100_five_135o7yej/run_1')
rid='b4d9ae54eb4143b99a5f6449f3f05260'
rec=list(root.glob('mlruns/*/'+rid));assert len(rec)==1,rec
print('IDENTITY',rid,'read_only_no_model_execution')
metrics=rec[0]/'metrics'
for p in sorted(metrics.glob('*')):
 if re.search('train|valid|loss|mse',p.name,re.I):
  rows=p.read_text().splitlines();assert len(rows)<=200
  print('METRIC',p.name,json.dumps(rows))
logs=[p for p in root.rglob('*.log') if 'train -' in p.read_text(errors='replace')]
for p in logs:
 text=p.read_text(errors='replace');rows=re.findall(r'train (-?[\d.eE+]+), valid (-?[\d.eE+]+)',text)
 print('LOG',str(p),hashlib.sha256(p.read_bytes()).hexdigest(),'epochs',len(rows),'pairs',json.dumps(rows),'best',re.findall(r'best score:.*',text))
assert logs or any(re.search('train|valid|loss|mse',p.name,re.I) for p in metrics.glob('*')),'original trajectory absent'
PY
)
