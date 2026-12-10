(
set -eu
d=$(mktemp -d /tmp/gru_d_pilot_XXXXXX); cd "$d"; echo '===== A100_COPY_BEGIN: GRU_D_PILOT ====='; echo "output=$d"
trap 'rc=$?; if [ "$rc" != 0 ]; then tail -8 "$d/formal/qrun.log" 2>/dev/null || tail -8 "$d/check/qrun.log" 2>/dev/null || :; fi; echo "exit=$rc"; echo "===== A100_COPY_END: GRU_D_PILOT ====="' EXIT
export PYTHONHASHSEED=20261123 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
python3 - <<'CODE'
import base64,zlib,hashlib,pathlib
s=zlib.decompress(base64.b64decode("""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
3X8PfnL/VoAs/g9ED2vZ""")); assert hashlib.sha256(s).hexdigest()=="6b7b67d36194face3ed861fd1253817559165bdf83db5cbf2c2d7324b985de81"; pathlib.Path("dpilot.py").write_bytes(s)
CODE
apps(){ nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader; }
for mode in check formal; do
 mkdir "$d/$mode"; cd "$d/$mode"
 while :; do jobs=$(apps); [ -z "$jobs" ] && break; echo "WAIT GPU 2: $jobs"; sleep 20; done
 echo "starting $mode log=$PWD/qrun.log"
 python3 -u ../dpilot.py cuda "$mode" /tmp/gru_c_five_ekfydv9_/seeded.yaml >qrun.log 2>&1 & p=$!
 while kill -0 "$p" 2>/dev/null; do apps >>occupancy || echo unknown >>occupancy; sleep 3; done
 wait "$p"; awk -v p="$p" 'NF && $1!=p' occupancy | sort -u > foreign
 if [ "$mode" = check ]; then grep '^RESUME_PASS' qrun.log; fi
done
python3 - <<'PY'
import json,re,pandas as pd
from pathlib import Path
f,=Path('mlruns').glob('*/*/metrics'); keys=['IC','ICIR','Rank IC','Rank ICIR']+[f'1day.excess_return_{c}_cost.{k}' for c in ('with','without') for k in ('mean','std','annualized_return','information_ratio','max_drawdown')]
m={k:(f/k).read_text().splitlines()[-1].split()[1] for k in keys}; r=pd.read_pickle(f.parent/'artifacts/sig_analysis/ric.pkl'); assert len(r)==871
t=Path('qrun.log').read_text(); print(json.dumps(dict(metrics=m,recorder=f.parent.name,seconds=float(Path('elapsed').read_text()),epochs=len(re.findall(r'Epoch\d+:',t)),best=re.findall(r'best score:.*?@\s*(\d+)',t),rank_mean=float(r.mean()),rank_sd=float(r.std()),foreign=Path('foreign').read_text().splitlines())))
PY
)
