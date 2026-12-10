#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
py=/usr/local/python3.12.13/bin/python3.12
sha256sum -c source.sha256
binary=cannbot_reg/build/libop_l1_dw_rna_reg.so
if [[ ${1:-} == --preflight && $# == 1 ]]; then
    export ASCEND_RT_VISIBLE_DEVICES=
    "$py" -u npu_l1_dw_check.py --preflight
    if [[ -f cannbot_reg/build.sh ]]; then
        start=$SECONDS
        if timeout --signal=TERM --kill-after=5s 80s bash cannbot_reg/build.sh -DPython3_EXECUTABLE="$py"; then
            test -f "$binary"
            sha256sum "$binary" | tee cannbot_build.sha256
            printf 'RESULT cannbot_build {"status":0,"seconds":%s}\n' "$((SECONDS - start))"
        else
            result=$?
            printf 'RESULT cannbot_build {"status":%s,"seconds":%s}\n' "$result" "$((SECONDS - start))"
            exit "$result"
        fi
    fi
    exit 0
fi
if [[ $# != 0 || ${MODEL_DEVICE_QUEUE_OWNER:-} != GRU ]]; then
    echo 'This device entry requires the shared GRU FIFO lease' >&2
    exit 78
fi
export ASCEND_RT_VISIBLE_DEVICES=0
unset GRU_L1_RNA_LIBRARY
if [[ -f cannbot_build.sha256 ]]; then
    sha256sum -c cannbot_build.sha256
    export GRU_L1_RNA_LIBRARY="$PWD/$binary"
fi
exec "$py" -u npu_l1_dw_check.py
