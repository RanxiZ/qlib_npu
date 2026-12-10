#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c source.sha256
queue=/workspace/.model_device_queue/v1/run.py
printf '%s  %s\n' cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$queue" | sha256sum -c
python3 "$queue" --kind npu --index 0 --inspect | python3 -c 'import sys,json;d=json.load(sys.stdin);assert d["inventory"]["physical"]=="0000:91:00.0";print(json.dumps(d))'
mkdir launch_once
exec python3 "$queue" --kind npu --index 0 --model ALSTM --task ALSTM-FullCompatibility-V1-two --task-seconds 240 -- bash -c '
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/workspace/qlib_alstm_github_1902eb3:/workspace/alstm_nativeact_v2.GvoSwm"
exec /usr/local/python3.12.13/bin/python3.12 -u run_two.py'
