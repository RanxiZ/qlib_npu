#!/usr/bin/env bash
set -euo pipefail
stage=$1
manifest=$2
digest=$3
here=$(cd "$(dirname "$0")" && pwd)
case "$stage" in
  pair) budget=150 ;;
  system) budget=210
    pair_receipt=${4:?pair receipt required}
    paired_sha=${5:?checksum of the pair receipt reviewed for numerical benefit required}
    printf '%s  %s\n' "$paired_sha" "$pair_receipt" | sha256sum -c
    python3 - "$pair_receipt" "$digest" <<'PY'
import json,sys
from pathlib import Path
lines=Path(sys.argv[1]).read_text().splitlines()
events={r['event']:r for r in (json.loads(s) for s in lines if s.startswith('{"event":'))}
assert events['lease_acquired']['task']=='ALSTM-shared-revision-pair'
assert events['lease_acquired']['ticket']==events['lease_released']['ticket']
assert events['device_start']['inventory']['physical']=='0000:91:00.0'
assert not events['device_start']['inventory']['pids']
assert events['task_exit']['code']==0 and not events['task_exit']['tainted'] and not events['task_exit']['timed_out']
assert 'ALSTM_NATIVE_PAIR_DONE_NO_UPDATE' in lines
rows=[json.loads(s.split(' ',1)[1]) for s in lines if s.startswith('ALSTM_NATIVE_PAIR ')]
assert [(r['layer'],r['step']) for r in rows]==[(0,1),(1,19)]
assert all(r['revision']['manifest_sha']==sys.argv[2] for r in rows)
PY
    ;;
  *) exit 2 ;;
esac
manifest=$(realpath "$manifest")
queue=/workspace/.model_device_queue/v1/run.py
printf '%s  %s\n' cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$queue" | sha256sum -c
python3 "$queue" --kind npu --index 0 --inspect | python3 -c '
import json,sys
line=sys.stdin.read()
assert json.loads(line)["inventory"]["physical"]=="0000:91:00.0", "unexpected 950PR"
print(line,end="")'
cd "$here"
exec python3 "$queue" --kind npu --index 0 --model ALSTM --task "ALSTM-shared-revision-$stage" --task-seconds "$budget" -- \
  bash -ec 'source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/workspace/qlib_alstm_github_1902eb3:${PYTHONPATH:-}"
export ALIGNED_GRU_DIR=/workspace/gru_alignment/aligned_gru_Q2UJeE
exec /usr/local/python3.12.13/bin/python3.12 -u run_revision.py "$@"' alstm "$stage" "$manifest" "$digest"
