set -eo pipefail
cd /workspace/alstm_phase2
exec 9>queue.lock
flock -n 9 || exit 0
test ! -f runs/head.ok || exit 0
cd source/examples
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PATH=/usr/local/python3.12.13/bin:$PATH PYTHONPATH=/workspace/alstm_phase2/source MODE=B ALSTM_SIDE=NPU OUT=/workspace/alstm_phase2/runs
idle=0
while ((idle<3)); do
    if npu-smi info | grep 'No running processes found in NPU 0' >/dev/null; then idle=$((idle+1)); sleep 2; else idle=0; sleep 15; fi
done
python3 -Bu /workspace/alstm_phase2/head.py > "$OUT/probe.log" 2>&1
touch "$OUT/head.ok"
