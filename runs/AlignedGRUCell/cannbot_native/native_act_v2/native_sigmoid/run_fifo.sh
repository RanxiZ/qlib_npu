#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
for dir in full_tanh native_sigmoid; do
  (cd "$dir" && bash build.sh)
done
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export ASCEND_RT_VISIBLE_DEVICES=0
exec /usr/local/python3.12.13/bin/python3.12 probe.py
