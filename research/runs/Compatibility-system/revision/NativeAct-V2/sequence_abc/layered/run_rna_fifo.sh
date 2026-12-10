#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=/workspace/alstm_nativeact_v2.GvoSwm
queue=/workspace/.model_device_queue/v1/run.py
manifest="$base/release/manifest.json"
digest=73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce
cd "$here"
sha256sum -c rna_source.sha256
# train_step imports this legacy file relative to its current working directory.
first_layer="$base/first_layer.py"
printf '%s  %s\n' 36de0397a4bcc0c418626f508eb05af73776164066e5760bd7a27a4ab22748fe "$first_layer" | sha256sum -c
if [[ ! -e first_layer.py ]]; then ln -s "$first_layer" first_layer.py; fi
[[ $(realpath first_layer.py) == "$first_layer" ]]
python3 - <<'PY_SOURCE'
from pathlib import Path
for name in ("first_layer.py", "l1_input_rna.py", "rna_training_path.py", "rna_system_regression.py"):
    compile(Path(name).read_bytes(), name, "exec")
PY_SOURCE
printf '%s  %s\n' "$digest" "$manifest" cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$queue" | sha256sum -c
python3 "$queue" --kind npu --index 0 --inspect | python3 -c '
import json,sys
line=sys.stdin.read()
assert json.loads(line)["inventory"]["physical"] == "0000:91:00.0", "unexpected 950PR"
print(line,end="")'
# Only this isolated validation directory may consume its launch marker.
(set -o noclobber; printf '%s\n' "$digest" > .rna_fifo_launch)
exec python3 "$queue" --kind npu --index 0 --model ALSTM --task ALSTM-L1InputRNA-real-two     --task-seconds 210 -- bash -ec '
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/workspace/qlib_alstm_github_1902eb3:$1"
export ALIGNED_GRU_DIR=/workspace/gru_alignment/aligned_gru_Q2UJeE
exec /usr/local/python3.12.13/bin/python3.12 -u rna_system_regression.py "$2" "$3"
' alstm "$base" "$manifest" "$digest"
