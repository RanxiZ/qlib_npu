set -eu
side=$1; cfg=$2; py=$3; root=$PWD
if [ "$side" = npu ]; then
 source /usr/local/Ascend/cann-9.1.0/set_env.sh
 export PYTHONPATH=/workspace/gru_publish_20261124
fi
export PYTHONHASHSEED=20261123 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
for mode in check formal; do
 mkdir "$mode"; cd "$root/$mode"
 if [ "$side" = npu ]; then until npu-smi info | grep -q 'No running processes found in NPU 0'; do sleep 15; done; fi
 "$py" -c 'import time; print(time.monotonic())' > start
 "$py" -u "$root/dpilot.py" "$side" "$mode" "$cfg" >qrun.log 2>&1 & pid=$!
 while kill -0 "$pid" 2>/dev/null; do
   if [ "$side" = npu ]; then
    table=$(npu-smi info); other=$(echo "$table" | awk -F'|' -v me="$pid" '$2 ~ /^ *0 *$/ && $3 ~ /^ *[0-9]+ *$/ && $3+0!=me {print $3+0}')
    if [ -n "$other" ]; then kill -STOP "$pid" || :; echo "$other" >> contention; while npu-smi info | awk -F'|' -v me="$pid" '$2 ~ /^ *0 *$/ && $3 ~ /^ *[0-9]+ *$/ && $3+0!=me {f=1} END{exit !f}'; do sleep 10; done; kill -CONT "$pid" || :; fi
   fi
   sleep 2
 done
 wait "$pid"
 if [ "$mode" = check ]; then grep RESUME_PASS qrun.log; fi
 cd "$root"
done
