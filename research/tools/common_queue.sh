set -eo pipefail
cd /workspace/alstm_phase2
exec 9>runs/common_npu.lock
flock -n 9 || exit 0
test ! -s runs/common_npu.exit || exit 0
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONDONTWRITEBYTECODE=1
idle=0
while (( idle < 3 )); do
 if npu-smi info | grep 'No running processes found in NPU 0' >/dev/null; then idle=$((idle+1));sleep 2;else idle=0;sleep 15;fi
done
set +e
/usr/local/python3.12.13/bin/python3 -Bu common_window.py npu >runs/common_npu.log 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null; do date -u +%FT%TZ; npu-smi info | tail -5; sleep 2; done >runs/common_npu_device.log
wait "$worker"; echo "$?" >runs/common_npu.exit
