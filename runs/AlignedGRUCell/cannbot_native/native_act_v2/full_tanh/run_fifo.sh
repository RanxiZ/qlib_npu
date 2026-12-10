#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
for variant in old small_tanh full_tanh; do
  (cd "$variant" && bash build.sh)
done
(
  cd full_tanh
  c++ -std=c++17 -O2 -shared -fPIC -fno-fast-math -ffp-contract=off check_primitives.cpp -o libreference.so
)
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export ASCEND_RT_VISIBLE_DEVICES=0
exec /usr/local/python3.12.13/bin/python3.12 probe_fifo.py
