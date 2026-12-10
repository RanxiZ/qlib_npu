set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
while ! npu-smi info | grep -q 'No running processes found in NPU 0'; do sleep 5; done
mkdir signal.once
/usr/bin/time -f '%e' -o seconds timeout 180 /usr/local/python3.12.13/bin/python3.12 -u signals.py >signal.log 2>&1
