#!/usr/bin/env bash
set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
asc=/usr/local/Ascend/cann-9.1.0/asc
bisheng -I"$asc/../include" -I"$asc" -I"$asc/include" -I"$asc/include/basic_api" \
    -I"$asc/include/interface" -O2 -fno-fast-math -ffp-contract=off -std=c++17 \
    -shared -fPIC --npu-arch=dav-3510 aligned_gru.asc -o libaligned_gru.so -lascendcl
