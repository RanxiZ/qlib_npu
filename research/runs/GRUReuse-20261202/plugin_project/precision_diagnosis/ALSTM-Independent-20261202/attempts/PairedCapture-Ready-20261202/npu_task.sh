set -euo pipefail
[[ ${MODEL_DEVICE_QUEUE_OWNER:-} == ALSTM ]]
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONHASHSEED=20261123 PYTHONDONTWRITEBYTECODE=1
cd /workspace/alstm_paired_capture_20261202
exec timeout -k 2 115 /usr/local/python3.12.13/bin/python3.12 capture.py --side npu --config /workspace/alstm_B_five_20261125/seeded.yaml --out result
