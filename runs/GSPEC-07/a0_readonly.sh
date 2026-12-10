(
set -euo pipefail
echo GRU_GSPEC07_BEGIN
trap 'echo "GRU_GSPEC07_END status=$?"' EXIT
python3 - <<'PY'
from pathlib import Path
import hashlib, json
import pandas as pd

root = Path('/tmp/gru_a100_five_135o7yej')
recorder = 'b4d9ae54eb4143b99a5f6449f3f05260'
art, = root.glob(f'run_1/mlruns/*/{recorder}/artifacts/portfolio_analysis')
r = pd.read_pickle(art/'report_normal_1day.pkl')
assert len(r)==871 and r.index.is_unique and r.index.is_monotonic_increasing
gross = r['return']-r['bench']
v = pd.DataFrame({'gross':gross,'net':gross-r['cost'],'cost':r['cost']})
assert abs(v.gross.mean()-0.00034662210290025195)<1e-15
assert abs(v.net.mean()-0.00016320613088451243)<1e-15
calendar = '\n'.join(r.index.strftime('%Y-%m-%d')).encode()
print('RESULT identity',recorder,len(r),hashlib.sha256(calendar).hexdigest())
for period,g in v.groupby(r.index.to_period('Q').astype(str)):
    print('RESULT quarter',period,len(g),json.dumps(g.sum().to_dict(),allow_nan=False))
PY
)
