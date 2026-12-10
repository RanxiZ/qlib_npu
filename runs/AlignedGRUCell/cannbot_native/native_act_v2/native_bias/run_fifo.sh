#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
(cd native_bias && bash build.sh)
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export ASCEND_RT_VISIBLE_DEVICES=0
py=/usr/local/python3.12.13/bin/python3.12
"$py" bias_check.py
exec "$py" real_steps.py
