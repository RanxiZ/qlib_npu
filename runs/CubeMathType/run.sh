set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/gru_publish_20261124 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
py=/usr/local/python3.12.13/bin/python3.12
npu-smi info > device_before.log
if ! grep -q 'No running processes found' device_before.log; then
    cat device_before.log
    exit 2
fi
timeout 90 "$py" -u capture.py > capture.log 2>&1 || { tail -35 capture.log; exit 1; }
for spec in '0 0 0' '3 0 0' '4 0 0' '4 1 0' '4 1 1'; do
    read -r mode hf order <<<"$spec"
    log="${mode}_${hf}_${order}.log"
    rc=0
    timeout 50 "$py" -u probe.py "$mode" "$hf" "$order" >"$log" 2>&1 || rc=$?
    echo "PROCESS_STATUS $spec $rc"
    grep -E '^SETTINGS|^RESULT' "$log" || tail -10 "$log"
done
grep -E '^OPERANDS|^STOP_NO_UPDATE' capture.log
npu-smi info > device_after.log
