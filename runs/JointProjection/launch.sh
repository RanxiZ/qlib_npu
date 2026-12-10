set -e
cd /workspace/gru_alignment
dir=$(mktemp -d joint_projection_XXXXXX)
cd "$dir"
echo "$PWD"
cat > probe.py
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
until npu-smi info | grep -q 'No running processes found in NPU 0'; do sleep 10; done
PYTHONPATH=/workspace/gru_publish_20261124 PYTHONHASHSEED=20261123 /usr/local/python3.12.13/bin/python3.12 -u probe.py >probe.log 2>&1 &
task=$!
foreign() {
    npu-smi info | awk -F'|' -v me="$task" '$2 ~ /^ *0 *$/ && $3 ~ /^ *[0-9]+ *$/ && $3+0!=me {f=1} END{exit !f}'
}
while kill -0 "$task" 2>/dev/null; do
    if foreign; then
        kill -STOP "$task" || true
        date >> contention
        while foreign; do sleep 10; done
        kill -CONT "$task" || true
    fi
    sleep 2
done
wait "$task" || { tail -18 probe.log; exit 1; }
grep -E '^(numeric|performance|shapes|trace|PASS)' probe.log
if test -f contention; then cat contention; fi
