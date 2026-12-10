set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
py=/usr/local/python3.12.13/bin/python3.12
while ! npu-smi info | grep -q 'No running processes found in NPU 0'; do sleep 10; done
"$py" -u candidate.py preflight >preflight.log 2>&1
mkdir once
(while true; do date +%s; npu-smi info; sleep 3; done) >device.txt 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
/usr/bin/time -f '%e' -o seconds timeout -k 2 840 "$py" -u candidate.py run >qrun.log 2>&1
