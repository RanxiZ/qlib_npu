#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
# This file is prepared, not authorized to execute by its existence.
sha256sum -c source.sha256
base=/workspace/alstm_nativeact_v2.GvoSwm
[[ ! -e release ]] && ln -s "$base/release" release
[[ $(realpath release) == "$base/release" ]]
queue=/workspace/.model_device_queue/v1/run.py
printf '%s  %s\n' cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$queue" | sha256sum -c
python3 "$queue" --kind npu --index 0 --inspect | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["inventory"]["physical"]=="0000:91:00.0"; print(json.dumps(d))'
exec python3 "$queue" --kind npu --index 0 --model ALSTM --task ALSTM-L1InputRNA-full-qrun --task-seconds 900 -- bash "$here/launch.sh"
