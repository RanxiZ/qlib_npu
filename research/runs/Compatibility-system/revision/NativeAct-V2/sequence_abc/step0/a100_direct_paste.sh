bash <<'ALSTM_STEP0'
set -euo pipefail
echo ALSTM_CUDNN_STEP0_BEGIN
trap 'printf "ALSTM_CUDNN_STEP0_END status=%s\n" "$?"' EXIT
uuid=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
work=$(mktemp -d /tmp/alstm_cudnn_step0.XXXXXX)
echo "LOCAL $work"
base64 -d > "$work/packed.z" <<'ALSTM_PAYLOAD'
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
ALSTM_PAYLOAD
printf '%s  %s\n' 8c22ae4e143985bab29c3a9cdeb5869b02ead22a6e2de1700d03a819e7430aa8 "$work/packed.z" | sha256sum -c
/usr/bin/python - "$work" <<'ALSTM_UNPACK'
import json, sys, zlib
from pathlib import Path
p = Path(sys.argv[1])
files = json.loads(zlib.decompress((p / "packed.z").read_bytes()))
assert set(files) == {"probe.py", "probe_step0.py", "expected.json"}
for name, code in files.items():
    (p / name).write_text(code)
ALSTM_UNPACK
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG="$work/cudnn_api.log"
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
cd "$work"
echo 'RUN_MODE direct_gpu2'
rc=0
/usr/bin/python -u - "$uuid" "$work" <<'ALSTM_DIRECT' || rc=$?
import subprocess as sp
import sys
import time
from pathlib import Path

uuid, work = sys.argv[1:]
work = Path(work)
def query(option, budget=5):
    return sp.check_output(["nvidia-smi", "-i", uuid, option, "--format=csv,noheader,nounits"],
                           text=True, timeout=budget).strip()

def pids(budget=5):
    return {int(pid) for pid in query("--query-compute-apps=pid", budget).splitlines() if pid.strip()}

inventory = query("--query-gpu=uuid,utilization.gpu,memory.used")
owners = pids()
print("GPU2_PREFLIGHT", inventory, "pids", sorted(owners))
if owners or inventory.split(",")[1].strip() != "0":
    raise SystemExit("GPU 2 is busy")
with (work / "receipt.log").open("w") as log:
    deadline = time.monotonic() + 180
    child = sp.Popen([sys.executable, "-u", str(work / "probe_step0.py"), str(work)], stdout=log, stderr=sp.STDOUT)
    try:
        last_seen = None
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                child.kill()
                child.wait()
                raise SystemExit(124)
            try:
                visible = pids(min(5, left))
            except sp.TimeoutExpired:
                if deadline - time.monotonic() <= 0:
                    child.kill()
                    child.wait()
                    raise SystemExit(124)
                print("GPU2_PROCESS_CHECK_TIMEOUT")
                raise SystemExit(125)
            if visible != last_seen:
                print("GPU2_COMPUTE_PIDS", sorted(visible), "local_child_pid", child.pid)
                last_seen = visible
            # NVML can report a host PID while Popen reports a container PID.
            # With the GPU reserved and an empty preflight, a single PID is expected.
            if len(visible) > 1:
                print("GPU2_MULTIPLE_COMPUTE_PIDS", sorted(visible))
                raise SystemExit(125)
            left = deadline - time.monotonic()
            if left <= 0:
                child.kill()
                child.wait()
                raise SystemExit(124)
            try:
                raise SystemExit(child.wait(timeout=min(2, left)))
            except sp.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except sp.TimeoutExpired:
                child.kill()
                child.wait()
ALSTM_DIRECT
if [[ -f "$work/receipt.log" ]]; then grep -E '^RESULT ' "$work/receipt.log" || true; fi
if ((rc)) && [[ -f "$work/receipt.log" ]]; then tail -12 "$work/receipt.log"; fi
exit "$rc"
ALSTM_STEP0
