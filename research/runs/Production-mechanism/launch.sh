set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONDONTWRITEBYTECODE=1
while ! npu-smi info | grep -q 'No running processes found in NPU 0'; do sleep 10; done
mkdir once
/usr/bin/time -f '%e' -o seconds timeout -k 2 178 /usr/local/python3.12.13/bin/python3.12 -u probe.py >probe.log 2>&1
