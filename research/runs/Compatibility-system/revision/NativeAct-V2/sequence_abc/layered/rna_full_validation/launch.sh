#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
# Invoke only after explicit authorization of this one 900-second qrun.
test "${MODEL_DEVICE_QUEUE_OWNER:-}" = ALSTM
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
sha256sum -c source.sha256
py=/usr/local/python3.12.13/bin/python3.12
mkdir once
/usr/bin/time -f '%e' -o seconds "$py" -u run.py >qrun.log 2>&1
"$py" -u collect.py >receipt.json
