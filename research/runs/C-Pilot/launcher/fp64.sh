(
set -eu
side=${ALSTM_SIDE:-A100}
echo "===== ${side}_COPY_BEGIN: ALSTM_CPILOT_FP64 ====="
trap 'echo "status=$? ===== ${side}_COPY_END: ALSTM_CPILOT_FP64 ====="' EXIT
if [ "$side" = A100 ]; then
  cd /home/h60072769/alstm_phase2_evidence/C-Pilot
  export SRC=/tmp/alstm_B_five_20261125/rank_replay_v2/rank_b.py RID=727046af371f4e70a35a406b1ed54058 CUDA_VISIBLE_DEVICES=''
  py=/usr/bin/python3
else
  cd /workspace/alstm_phase2/C-Pilot
  set +u; source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null; set -u
  export SRC=/workspace/alstm_B_five_20261125/rank_b.py RID=c5607e531b8244688fedc273939e697b PYTHONPATH=/workspace/qlib_alstm_github_1902eb3
  py=/usr/local/python3.12.13/bin/python3
fi
mkdir -p fp64; cd fp64; exec 9>lock; flock -n 9 || { echo '已有诊断进程'; exit 1; }
if [ ! -f complete ]; then
"$py" - <<'PY'
from pathlib import Path
import os,hashlib,json
p=Path(os.environ['SRC']); s=p.read_bytes(); assert hashlib.sha256(s).hexdigest()=='ac4054523cc26940054f62b253e7e65b12caabfa5b21422a86c64211c3cc8801'
s=s.decode(); rid=os.environ['RID']; assert json.loads(Path('../run01/result.json').read_text())['id']==rid
s=s[:s.index('old=Path(')]+f"old=Path('..').resolve()/'run01'\nrid={rid!r}\n"+s[s.index('art,=old.glob'):]
s=s.replace("old/'workflow.yaml'","old.parent/'seeded.yaml'")
s=s.replace("ic,ric=calc_ic", "restored=pd.read_pickle(out/'pred64.pkl');assert restored.equals(pred) and restored.score.dtype==np.float64;print('FP64_READBACK',len(pred),time.monotonic()-start,flush=True)\nic,ric=calc_ic")
s=s.replace("port,ind=backtest","start=time.monotonic();port,ind=backtest")
s+="\nprint('FP64_STATS',rid,len(ric),repr(float(ric.std())),len(delta),time.monotonic()-start,flush=True)\n"
Path('replay.py').write_text(s)
PY
"$py" -Bu replay.py >replay.log 2>&1 || { tail -12 replay.log; exit 1; }
touch complete
fi
grep -E '^FP64_(READBACK|STATS|METRICS|BUSINESS)' replay.log
)
