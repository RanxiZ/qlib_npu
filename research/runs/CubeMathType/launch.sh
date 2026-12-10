set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONPATH=/workspace/qlib_alstm_github_1902eb3 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
py=/usr/local/python3.12.13/bin/python3.12
while ! npu-smi info | grep -q 'No running processes found in NPU 0'; do sleep 10; done
mkdir once
timeout 120 "$py" -u operands.py >operands.log 2>&1
for spec in 'default off cube_last' 'default on cube_last' '0 off cube_last' '0 on cube_last' '3 off cube_last' '4 off cube_last' '4 on cube_last' '4 on hf_last'; do
  read -r mode hf order <<<"$spec"
  timeout 90 "$py" -u check.py "$mode" "$hf" "$order" >"${mode}_${hf}_${order}.log" 2>&1 || echo "PROCESS_FAILURE $spec $?"
done
